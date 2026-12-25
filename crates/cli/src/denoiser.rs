//! Downloads Open Image Denoise the first time a path traced render needs it.

use std::{
    env, fs,
    io::Read,
    path::{Path, PathBuf},
    sync::mpsc::{self, RecvTimeoutError},
    thread,
    time::Duration,
};

use anyhow::{Context, Result, bail, ensure};
use lumen_engine::render::{DenoiserSource, GpuSettings};
use sha2::{Digest, Sha256};

use crate::interrupt::Interrupt;

const VERSION: &str = "2.5.1";
/// `0` or `false` leaves the library to be installed by hand.
const DOWNLOAD_ENV: &str = "LUMEN_OIDN_DOWNLOAD";

/// The settings from the environment, with a denoiser that is downloaded if it isn't installed.
pub(super) fn gpu_settings() -> GpuSettings {
    let mut settings = GpuSettings::from_env();
    let allowed = !matches!(env::var(DOWNLOAD_ENV).as_deref(), Ok("0" | "false"));
    if allowed && matches!(settings.denoiser, DenoiserSource::Installed) {
        settings.denoiser =
            DenoiserSource::InstalledOr(|| install().map_err(|error| format!("{error:#}")));
    }
    settings
}

/// The release for this platform: its name, size in megabytes and SHA-256.
fn release() -> Option<(&'static str, u32, &'static str)> {
    Some(match (env::consts::OS, env::consts::ARCH) {
        ("linux", "x86_64") => (
            "x86_64.linux",
            67,
            "743c3e2aff8c220d5d70fe6cb970fb3d36f2702d2693c61d1d148e404cf37cd6",
        ),
        ("macos", "aarch64") => (
            "arm64.macos",
            51,
            "98e0aca8e7ab69e9f4f0191582a500fd8b0d9085d68662f18ab6469e934a6efd",
        ),
        ("macos", "x86_64") => (
            "x86_64.macos",
            52,
            "a4341639005a33ce0d944bd7c771ce34de1465be7eb3189b7c3b5b0064429832",
        ),
        _ => return None,
    })
}

/// The libraries of an earlier download, or of one made now.
fn install() -> Result<PathBuf> {
    let Some((platform, megabytes, digest)) = release() else {
        bail!("it isn't installed, and there is no download for this platform");
    };
    let folder = cache_dir()?.join(format!("oidn-{VERSION}"));
    // The libraries find each other only in a folder of this name.
    let libraries = folder.join("lib");
    if libraries.is_dir() {
        return Ok(libraries);
    }
    eprintln!(
        "downloading Open Image Denoise {VERSION} ({megabytes} MB) to {}, once, to denoise path \
         traced renders",
        folder.display()
    );
    let url = format!(
        "https://github.com/RenderKit/oidn/releases/download/v{VERSION}/oidn-{VERSION}.{platform}.tar.gz"
    );
    let archive = download(&url, megabytes).with_context(|| format!("couldn't download {url}"))?;
    unpack(&archive, digest, &folder)
        .with_context(|| format!("couldn't install it in {}", folder.display()))?;
    Ok(libraries)
}

fn cache_dir() -> Result<PathBuf> {
    let home = || env::home_dir().context("there is no home folder to keep the download in");
    let caches = match env::var_os("XDG_CACHE_HOME") {
        Some(caches) if !caches.is_empty() => caches.into(),
        _ if cfg!(target_os = "macos") => home()?.join("Library/Caches"),
        _ => home()?.join(".cache"),
    };
    Ok(caches.join("lumen"))
}

/// What is at `url`, unless the render is interrupted first.
fn download(url: &str, megabytes: u32) -> Result<Vec<u8>> {
    let (sender, receiver) = mpsc::channel();
    let url = url.to_owned();
    // Connecting and reading can block for long, so another thread does both.
    thread::spawn(move || sender.send(fetch(&url, megabytes)));
    loop {
        match receiver.recv_timeout(Duration::from_millis(50)) {
            Ok(archive) => return archive,
            Err(RecvTimeoutError::Timeout) if Interrupt::received() == 0 => {}
            Err(RecvTimeoutError::Timeout) => bail!("the render was interrupted"),
            Err(RecvTimeoutError::Disconnected) => bail!("the download stopped"),
        }
    }
}

/// What is at `url`, saying how far it is at each tenth of the expected `megabytes`.
fn fetch(url: &str, megabytes: u32) -> Result<Vec<u8>> {
    let client = reqwest::blocking::Client::builder()
        .connect_timeout(Duration::from_secs(15))
        .timeout(Duration::from_secs(600))
        .user_agent("lumen-cli")
        .build()?;
    let mut response = client.get(url).send()?.error_for_status()?;
    let tenth = u64::from(megabytes) * 100_000;
    let mut archive = Vec::new();
    for tenths in 1.. {
        if response.by_ref().take(tenth).read_to_end(&mut archive)? == 0 {
            break;
        }
        if tenths < 10 {
            eprintln!("downloaded {}%", tenths * 10);
        }
    }
    Ok(archive)
}

/// Puts the libraries of `archive` in the `lib` of `folder`, all of them or none.
fn unpack(archive: &[u8], digest: &str, folder: &Path) -> Result<()> {
    let found = format!("{:x}", Sha256::digest(archive));
    ensure!(
        found == digest,
        "the download's SHA-256 is {found}, not {digest}"
    );
    let parent = folder.parent().context("the folder has no parent")?;
    fs::create_dir_all(parent)?;
    let partial = tempfile::tempdir_in(parent)?;
    let libraries = partial.path().join("lib");
    fs::create_dir(&libraries)?;
    let mut archive = tar::Archive::new(flate2::read::GzDecoder::new(archive));
    for entry in archive.entries()? {
        let mut entry = entry?;
        let path = entry.path()?.into_owned();
        let library = path.parent().is_some_and(|parent| parent.ends_with("lib"));
        if let Some(name) = path.file_name().filter(|_| library)
            && !entry.header().entry_type().is_dir()
        {
            entry.unpack(libraries.join(name))?;
        }
    }
    match fs::rename(partial.path(), folder) {
        // Another render may have installed it meanwhile.
        Err(error) if !folder.is_dir() => Err(error.into()),
        _ => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_expected_archive_is_unpacked() {
        let mut archive = tar::Builder::new(flate2::write::GzEncoder::new(
            Vec::new(),
            flate2::Compression::fast(),
        ));
        for name in ["oidn/lib/libOpenImageDenoise.so.2", "oidn/bin/oidnTest"] {
            let mut header = tar::Header::new_gnu();
            header.set_size(3);
            header.set_mode(0o644);
            archive.append_data(&mut header, name, &b"abc"[..]).unwrap();
        }
        let archive = archive.into_inner().unwrap().finish().unwrap();
        let digest = format!("{:x}", Sha256::digest(&archive));
        let caches = tempfile::tempdir().unwrap();
        let folder = caches.path().join("lumen/oidn");

        assert!(unpack(&archive, &"0".repeat(64), &folder).is_err());
        assert!(!folder.exists());

        unpack(&archive, &digest, &folder).unwrap();
        let names: Vec<_> = fs::read_dir(folder.join("lib"))
            .unwrap()
            .map(|entry| entry.unwrap().file_name())
            .collect();
        assert_eq!(names, ["libOpenImageDenoise.so.2"]);
    }
}
