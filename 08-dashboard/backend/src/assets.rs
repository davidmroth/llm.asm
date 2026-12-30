//! Static dashboard pages and scripts.

use std::{
    fs,
    path::{Path, PathBuf},
};

pub struct AssetStore {
    root: PathBuf,
}

impl AssetStore {
    pub fn new(root: PathBuf) -> Self {
        Self { root }
    }

    pub fn read(&self, name: &str) -> std::io::Result<(Vec<u8>, &'static str)> {
        let relative = Path::new(name);
        if relative
            .components()
            .any(|part| !matches!(part, std::path::Component::Normal(_)))
        {
            return Err(std::io::Error::new(
                std::io::ErrorKind::NotFound,
                "asset path rejected",
            ));
        }
        let path = self.root.join(relative);
        let bytes = fs::read(path)?;
        Ok((bytes, content_type(name)))
    }
}

fn content_type(name: &str) -> &'static str {
    if name.ends_with(".html") {
        "text/html; charset=utf-8"
    } else if name.ends_with(".css") {
        "text/css; charset=utf-8"
    } else if name.ends_with(".js") {
        "text/javascript; charset=utf-8"
    } else if name.ends_with(".svg") {
        "image/svg+xml"
    } else {
        "application/octet-stream"
    }
}
