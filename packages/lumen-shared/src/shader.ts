import type { ShaderUniforms } from "@lumiscia/lumen-types";

import { shaderDefinition, type ShaderDefinition } from "./composition.js";
import { Expr, nodesRead } from "./expression-core.js";
import type {
  NodeInput,
  SurfaceShader,
  SurfaceShaderOptions,
  WgslShader,
  WgslShaderOptions,
  WgslUniformValues,
  WgslUniforms,
} from "./types.js";

/** The longest shader source, in UTF-8 bytes, the engine loads. */
const MAX_SHADER_SOURCE_BYTES = 256 * 1024;

export function wgslShader<TUniforms extends WgslUniforms = Record<never, never>>(
  options: WgslShaderOptions<TUniforms>,
): WgslShader<TUniforms> {
  const shader = prepared(options, "@group(0) @binding(1) ");
  return {
    source: shader.source,
    node: (values = {}, inputs) =>
      shader.named({
        type: "wgsl_shader" as const,
        params: shader.params(values),
        ...(inputs === undefined ? {} : { inputs }),
      }),
  };
}

export function surfaceShader<TUniforms extends WgslUniforms = Record<never, never>>(
  options: SurfaceShaderOptions<TUniforms>,
): SurfaceShader<TUniforms> {
  // The engine binds a material's uniforms itself.
  const shader = prepared(options, "");
  return {
    source: shader.source,
    material: (values = {}, input = {}) =>
      shader.named({
        ...input,
        type: "material_3d" as const,
        params: { ...input.params, ...shader.params(values) },
      }),
  };
}

function prepared(
  options: WgslShaderOptions<WgslUniforms> | SurfaceShaderOptions<WgslUniforms>,
  binding: string,
) {
  const { name } = options;
  if (name !== undefined && !/^[A-Za-z_][A-Za-z0-9_]*$/.test(name)) {
    throw new Error(
      `Shader name \`${name}\` must be letters, digits and \`_\`, not starting with a digit.`,
    );
  }
  const uniforms: WgslUniforms = options.uniforms ?? {};
  // Appended, since WGSL directives must lead the module and declarations may come in any order.
  const declarations = uniformDeclarations(uniforms, binding);
  const source = declarations === "" ? options.shader : `${options.shader}\n\n${declarations}`;
  const bytes = new TextEncoder().encode(source).byteLength;
  if (bytes > MAX_SHADER_SOURCE_BYTES) {
    throw new Error(
      `Shader source is ${bytes} bytes; a shader is limited to ${MAX_SHADER_SOURCE_BYTES} bytes.`,
    );
  }
  const definition: ShaderDefinition | undefined =
    name === undefined ? undefined : { name, source };
  return {
    source,
    params: (values: WgslUniformValues<WgslUniforms>) => {
      for (const [name, value] of Object.entries(values)) {
        const type = uniforms[name];
        if (type?.startsWith("vec3") && typeof value === "string" && value.length === 9) {
          throw new Error(`Uniform \`${name}\` is a vec3, so its colour cannot have alpha.`);
        }
        const length = Number(/^\s*array\s*<.*,\s*(\d+)\s*,?\s*>\s*$/.exec(type ?? "")?.[1]);
        if (Array.isArray(value) && value.length > length) {
          throw new Error(
            `Uniform \`${name}\` is a \`${type}\`, so it takes at most ${length} elements, got ${value.length}.`,
          );
        }
      }
      return {
        shader: definition === undefined ? source : `shader:${definition.name}`,
        uniforms: Object.fromEntries(
          Object.entries(values).map(([name, value]) => [name, lowerExpr(value)]),
        ) as ShaderUniforms,
      };
    },
    named: <TNode extends NodeInput>(node: TNode): TNode =>
      definition === undefined ? node : Object.assign(node, { [shaderDefinition]: definition }),
  };
}

function uniformDeclarations(uniforms: WgslUniforms, binding: string): string {
  const fields = Object.entries(uniforms);
  if (fields.length === 0) {
    return "";
  }

  const members = fields.map(([name, type]) => `    ${name}: ${type},\n`).join("");
  return `struct Uniforms {\n${members}}\n${binding}var<uniform> uniforms: Uniforms;\n`;
}

function lowerExpr(value: unknown): unknown {
  if (Array.isArray(value)) {
    return value.map(lowerExpr);
  }
  return value instanceof Expr && nodesRead(value).length === 0 ? value.toString() : value;
}
