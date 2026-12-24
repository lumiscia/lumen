//! Loads a material_3d's surface shader: checks what its source may declare, lays out its
//! uniforms and builds the module the scene draws it with.
//!
//! The module starts with the author's source, comments removed and lines kept, so a compile
//! error points at the author's line. Every name the source declares, and every name it uses that
//! starts with [`PREFIX`], gets the prefix, so the author's names never meet the engine's, which
//! never start with it.

use std::collections::HashSet;

use crate::node::processing::wgsl_shader::{
    MAX_SHADER_SOURCE_BYTES, ShaderInterface, strip_comments, struct_body, tokenize,
};

/// What the author's source is checked against alone: the colour helpers `wgsl_shader` has too,
/// and the surface types.
const PRELUDE: &str = wgsl!(color, "surface_prelude.wgsl");

const PREFIX: &str = "user_";

const UNIFORM_BINDING: &str = "@group(0) @binding(37) ";

/// The surface shader `source`'s uniform layout and the module the scene draws it with.
pub(crate) fn load(source: &str) -> Result<(ShaderInterface, String), String> {
    if source.len() > MAX_SHADER_SOURCE_BYTES {
        return Err(format!(
            "the shader is {} bytes; a shader is limited to {MAX_SHADER_SOURCE_BYTES} bytes",
            source.len()
        ));
    }
    let stripped = strip_comments(source);
    let tokens = tokenize(&stripped);
    let at = |index: usize, message: String| located(&stripped, tokens[index], message);
    let prelude = strip_comments(PRELUDE);
    let reserved: HashSet<&str> = declarations(&tokenize(&prelude))
        .map(|(_, name)| name)
        .collect();

    let mut uniform = None;
    let mut depth = 0i32;
    for (index, &token) in tokens.iter().enumerate() {
        let next = tokens.get(index + 1).copied();
        match token {
            "{" => depth += 1,
            "}" => depth -= 1,
            "@" if matches!(next, Some("group" | "binding")) => {
                return Err(at(
                    index,
                    "a surface shader declares no bindings; declare its uniforms as \
                     `var<uniform> u: Uniforms;` and the engine binds them"
                        .to_string(),
                ));
            }
            "@" if matches!(next, Some("vertex" | "fragment" | "compute")) => {
                return Err(at(
                    index,
                    "a surface shader has no entry points; the engine calls its `fn surface`"
                        .to_string(),
                ));
            }
            "override" if depth == 0 => {
                return Err(at(
                    index,
                    "a surface shader can't declare `override`; use a `const` or a uniform"
                        .to_string(),
                ));
            }
            "var" if depth == 0 => match &tokens[index + 1..] {
                ["<", "private", ">", ..] => {}
                ["<", "uniform", ">", _, ":", ty, ";", ..]
                    if uniform.is_none() && struct_body(&tokens, ty).is_some() =>
                {
                    uniform = Some((index, *ty));
                }
                ["<", "uniform", ..] if uniform.is_some() => {
                    return Err(at(index, "declare at most one `var<uniform>`".to_string()));
                }
                ["<", "uniform", ..] => {
                    return Err(at(
                        index,
                        "declare uniforms as `var<uniform> u: Uniforms;`, with `Uniforms` a \
                         struct the shader declares"
                            .to_string(),
                    ));
                }
                _ => {
                    return Err(at(
                        index,
                        "a surface shader declares only `var<private>` and one `var<uniform>`"
                            .to_string(),
                    ));
                }
            },
            _ => {}
        }
    }

    let declared: Vec<(usize, &str)> = declarations(&tokens).collect();
    if let Some(&(index, name)) = declared.iter().find(|(_, name)| reserved.contains(name)) {
        return Err(at(
            index,
            format!("`{name}` is declared by the surface prelude; name it differently"),
        ));
    }
    let signature = "a surface shader defines \
                     `fn surface(in: SurfaceInput, material: Surface) -> Surface`";
    let Some(&(surface, _)) = declared
        .iter()
        .find(|&&(index, name)| name == "surface" && tokens[index - 1] == "fn")
    else {
        return Err(signature.to_string());
    };
    let header = &tokens[surface + 1..];
    let close = header
        .iter()
        .position(|&token| token == ")")
        .filter(|_| header.first() == Some(&"("));
    let params = close.map(|close| {
        header[1..close]
            .split(|&token| token == ",")
            .filter(|param| !param.is_empty())
            .map(|param| param.get(2..))
            .collect::<Vec<_>>()
    });
    let returns = close.and_then(|close| header.get(close + 1..close + 4));
    if params != Some(vec![Some(&["SurfaceInput"][..]), Some(&["Surface"][..])])
        || returns != Some(&["-", ">", "Surface"][..])
    {
        return Err(at(surface, signature.to_string()));
    }

    let interface = ShaderInterface::with_uniforms(
        <super::Material3d as crate::node::JsonNode>::KIND,
        &tokens,
        uniform.map(|(_, ty)| ty),
    )?;
    let bound = |rename: bool| {
        let names: HashSet<&str> = declared.iter().map(|&(_, name)| name).collect();
        rewritten(
            &stripped,
            &tokens,
            uniform.map(|(index, _)| index),
            |index| rename && renamed(&tokens, index, &names),
        )
    };
    #[cfg(not(target_arch = "wasm32"))]
    {
        let checked = bound(false);
        let assembled = format!("{checked}\n{PRELUDE}");
        if let Some(problem) =
            crate::node::processing::wgsl_compile::module_problem(&assembled, &checked)
        {
            return Err(problem);
        }
    }
    Ok((interface, module(bound(true))))
}

/// The surface types and the `lumen` globals, which the module declares after the author's source.
pub(super) const SURFACE_PRELUDE: &str = wgsl!("surface_prelude.wgsl");

fn module(source: String) -> String {
    const PROGRAMS: &str = wgsl!("surface.wgsl");
    format!(
        "{source}\n{SURFACE_PRELUDE}{}{PROGRAMS}",
        super::render::SHADER
    )
}

/// `message` with the line and column `token`, a slice of `source`, starts at.
fn located(source: &str, token: &str, message: String) -> String {
    let before = &source[..token.as_ptr() as usize - source.as_ptr() as usize];
    let line = before.matches('\n').count() + 1;
    let column = before.rsplit('\n').next().unwrap_or("").chars().count() + 1;
    format!("line {line}, column {column}: {message}")
}

/// The index and name of each module-scope declaration `tokens` make.
fn declarations<'a>(tokens: &[&'a str]) -> impl Iterator<Item = (usize, &'a str)> {
    let mut depth = 0i32;
    (0..tokens.len()).filter_map(move |index| {
        match tokens[index] {
            "{" => depth += 1,
            "}" => depth -= 1,
            "fn" | "struct" | "const" | "alias" | "override" if depth == 0 => {
                return tokens.get(index + 1).map(|&name| (index + 1, name));
            }
            "var" if depth == 0 => {
                let name = match tokens.get(index + 1) {
                    Some(&"<") => {
                        index + tokens[index..].iter().position(|&token| token == ">")? + 1
                    }
                    _ => index + 1,
                };
                return tokens.get(name).map(|&token| (name, token));
            }
            _ => {}
        }
        None
    })
}

/// Whether the token at `index` names something the author declared, so takes [`PREFIX`]: a name
/// in `declared`, or one already starting with the prefix, that is no field, member or attribute.
fn renamed(tokens: &[&str], index: usize, declared: &HashSet<&str>) -> bool {
    let token = tokens[index];
    let is_name = token.starts_with(|char: char| char.is_alphabetic() || char == '_');
    if !is_name || !(declared.contains(token) || token.starts_with(PREFIX)) {
        return false;
    }
    let after = index.checked_sub(1).map(|before| tokens[before]);
    !matches!(after, Some("." | "@")) && !is_member(tokens, index)
}

/// Whether the token at `index` is a member's name in a struct declaration.
fn is_member(tokens: &[&str], index: usize) -> bool {
    if tokens.get(index + 1) != Some(&":") {
        return false;
    }
    let mut depth = 0i32;
    for before in (0..index).rev() {
        match tokens[before] {
            "}" => depth += 1,
            "{" if depth == 0 => {
                return before >= 2 && tokens[before - 2] == "struct";
            }
            "{" => depth -= 1,
            _ => {}
        }
    }
    false
}

/// `source` with each of its `tokens` that `rename` picks prefixed with [`PREFIX`], and the
/// engine's binding attributes before the `var<uniform>` at `uniform`.
fn rewritten(
    source: &str,
    tokens: &[&str],
    uniform: Option<usize>,
    rename: impl Fn(usize) -> bool,
) -> String {
    let mut out = String::with_capacity(source.len() + source.len() / 8);
    let mut copied = 0;
    for (index, token) in tokens.iter().enumerate() {
        let start = token.as_ptr() as usize - source.as_ptr() as usize;
        let insert = match () {
            _ if uniform == Some(index) => UNIFORM_BINDING,
            _ if rename(index) => PREFIX,
            _ => continue,
        };
        out.push_str(&source[copied..start]);
        out.push_str(insert);
        copied = start;
    }
    out.push_str(&source[copied..]);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    const SHADER: &str = "
struct Uniforms { glow: f32, shade: vec3<f32> }
var<uniform> u: Uniforms;
const objects = 2.0;
struct Light { shade: f32 }
fn shade(light: Light) -> f32 { return light.shade * objects; }
fn surface(in: SurfaceInput, material: Surface) -> Surface {
    var out = material;
    out.emissive = u.shade * shade(Light(u.glow)) + vec3<f32>(lumen.time);
    return out;
}
";

    #[test]
    fn renames_what_the_author_declares() {
        let (interface, module) = load(SHADER).unwrap();
        assert!(
            interface.check_uniform_size(32).is_ok() && interface.check_uniform_size(16).is_err()
        );
        let source = module
            .split_once("\n// ")
            .map_or(module.as_str(), |(source, _)| source);
        assert!(source.contains("struct user_Uniforms { glow: f32, shade: vec3<f32> }"));
        assert!(source.contains("@group(0) @binding(37) var<uniform> user_u: user_Uniforms;"));
        assert!(source.contains("fn user_shade(light: user_Light) -> f32"));
        assert!(source.contains("return light.shade * user_objects;"));
        assert!(source.contains("u.shade * user_shade(user_Light(user_u.glow))"));
        assert!(source.contains("vec3<f32>(lumen.time)"));
        assert_eq!(source.lines().count(), SHADER.lines().count());
        // WebGPU without optional features gives naga none of its capabilities.
        let parsed = naga::front::wgsl::parse_str(&module).unwrap();
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::empty(),
        )
        .validate(&parsed)
        .unwrap();
    }

    #[test]
    fn engine_names_never_take_the_prefix() {
        let engine = strip_comments(&module(String::new()));
        let tokens = tokenize(&engine);
        assert!(
            declarations(&tokens).all(|(_, name)| !name.starts_with(PREFIX)),
            "an engine declaration starts with `{PREFIX}`"
        );
    }

    #[test]
    fn refusals_point_at_the_line() {
        let refused = |source: &str| load(source).unwrap_err();
        let surface =
            "fn surface(in: SurfaceInput, material: Surface) -> Surface { return material; }";
        assert!(
            refused(&format!(
                "{surface}\n@group(0) @binding(0) var t: texture_2d<f32>;"
            ))
            .starts_with("line 2, column 1: a surface shader declares no bindings")
        );
        assert!(refused(&format!("{surface}\n\nvar<workgroup> w: f32;")).starts_with("line 3,"));
        assert!(refused(&format!("{surface}\noverride o = 1.0;")).contains("`override`"));
        assert!(
            refused(&format!("{surface}\n@fragment fn main() {{}}")).contains("no entry points")
        );
        assert!(
            refused(&format!("{surface}\nstruct Surface {{ a: f32 }}"))
                .contains("`Surface` is declared by the surface prelude")
        );
        assert!(refused("fn surface(m: Surface) -> Surface { return m; }").contains("line 1"));
        assert!(refused("fn surface) -> Surface { return material; }").contains("line 1"));
    }
}
