use base64::{Engine, engine::general_purpose::STANDARD};
use image::{ImageFormat, ImageReader, Limits, RgbImage, imageops};
use std::{
    env,
    io::{self, Cursor},
    process::Stdio,
};
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    process::Command,
};

const MAX_PIXELS: u32 = 16_777_216;

fn pixel_limit() -> io::Result<u32> {
    match env::var("VISION_MAX_PIXELS") {
        Err(env::VarError::NotPresent) => Ok(MAX_PIXELS),
        value => value
            .ok()
            .and_then(|v| v.parse().ok())
            .filter(|n| (65536..=MAX_PIXELS).contains(n))
            .ok_or_else(|| io::Error::other("invalid VISION_MAX_PIXELS")),
    }
}

fn resize(w: u32, h: u32, limit: u32) -> Result<(u32, u32), &'static str> {
    if w.min(h) == 0
        || w.max(h) > 65536
        || w.max(h) > 200 * w.min(h)
        || u64::from(w) * u64::from(h) > 4 * u64::from(MAX_PIXELS)
    {
        return Err("invalid image dimensions");
    }
    let round = |n| ((n as f64 / 32.).round_ties_even() as u32).max(1) * 32;
    let area = round(w) * round(h);
    let scale = (f64::from(area.clamp(65536, limit)) / f64::from(w * h)).sqrt();
    let side = |n| {
        let units = f64::from(n) * scale / 32.;
        if area < 65536 {
            units.ceil() as u32 * 32
        } else if area > limit {
            (units.floor() as u32).max(1) * 32
        } else {
            round(n)
        }
    };
    let dims = (side(w), side(h));
    if dims.0 * dims.1 > limit {
        return Err("image exceeds vision pixel limit");
    }
    Ok(dims)
}

pub fn decode(url: &str, prior: &[RgbImage]) -> Result<RgbImage, &'static str> {
    if prior.len() >= 8 {
        return Err("at most 8 images");
    }
    let (mime, data) = url.split_once(',').ok_or("expected image data URL")?;
    let format = match mime {
        "data:image/png;base64" => ImageFormat::Png,
        "data:image/jpeg;base64" => ImageFormat::Jpeg,
        "data:image/webp;base64" => ImageFormat::WebP,
        _ => return Err("expected base64 PNG, JPEG or WebP"),
    };
    let bytes = STANDARD.decode(data).map_err(|_| "invalid base64 image")?;
    let reader = || {
        let mut r = ImageReader::with_format(Cursor::new(&bytes), format);
        let mut limits = Limits::default();
        limits.max_alloc = Some(256 << 20);
        limits.max_image_width = Some(65536);
        limits.max_image_height = Some(65536);
        r.limits(limits);
        r
    };
    let (w, h) = reader()
        .into_dimensions()
        .map_err(|_| "invalid image header")?;
    let (rw, rh) = resize(
        w,
        h,
        pixel_limit().map_err(|_| "invalid vision pixel limit")?,
    )?;
    if rw * rh + prior.iter().map(|i| i.width() * i.height()).sum::<u32>() > MAX_PIXELS {
        return Err("combined image budget exceeded");
    }
    let rgb = reader()
        .decode()
        .map_err(|_| "invalid or oversized image")?
        .into_rgb8();
    Ok(if (w, h) == (rw, rh) {
        rgb
    } else {
        imageops::resize(&rgb, rw, rh, imageops::FilterType::CatmullRom)
    })
}

pub fn command(profile: crate::qwen::Profile) -> io::Result<Option<Command>> {
    let (bin_key, weights_key, _) = profile.vision_config();
    match (env::var_os(bin_key), env::var_os(weights_key)) {
        (None, None) => Ok(None),
        (Some(bin), Some(weights)) if !bin.is_empty() && !weights.is_empty() => {
            pixel_limit()?;
            std::fs::File::open(&weights)?;
            std::fs::metadata(&bin)?;
            let mut command = Command::new(bin);
            if let Some(devices) = env::var_os("VISION_CUDA_VISIBLE_DEVICES") {
                command.env("CUDA_VISIBLE_DEVICES", devices);
            }
            command
                .arg(weights)
                .env_remove("API_KEY")
                .process_group(0)
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .kill_on_drop(true);
            Ok(Some(command))
        }
        _ => Err(io::Error::other(format!(
            "set both {bin_key} and {weights_key} or neither",
        ))),
    }
}

pub async fn encode(
    command: &mut Command,
    images: &[RgbImage],
    profile: crate::qwen::Profile,
) -> io::Result<Vec<u8>> {
    let (_, _, hidden) = profile.vision_config();
    let mut child = command.spawn()?;
    let input = child
        .stdin
        .as_mut()
        .ok_or_else(|| io::Error::other("missing encoder stdin"))?;
    let output = child
        .stdout
        .as_mut()
        .ok_or_else(|| io::Error::other("missing encoder stdout"))?;
    let mut stderr = child.stderr.take();
    let mut frame = (images.len() as u32).to_le_bytes().to_vec();
    for image in images {
        let (w, h) = image.dimensions();
        input.write_u32_le(w).await?;
        input.write_u32_le(h).await?;
        input.write_all(image.as_raw()).await?;
        frame.extend((h / 32).to_le_bytes());
        frame.extend((w / 32).to_le_bytes());
        let offset = frame.len();
        frame.resize(offset + (w * h / 1024) as usize * hidden * 2, 0);
        if let Err(error) = output.read_exact(&mut frame[offset..]).await {
            return Err(encoder_failure(&mut child, stderr.as_mut(), error).await);
        }
    }
    // Closing stdin ends the encoder's frame loop and releases its GPU context.
    drop(child.stdin.take());
    drop(child.stdout.take());
    let status = child.wait().await?;
    if !status.success() {
        return Err(encoder_status_error(status, stderr.as_mut()).await);
    }
    Ok(frame)
}

async fn encoder_failure(
    child: &mut tokio::process::Child,
    stderr: Option<&mut tokio::process::ChildStderr>,
    error: io::Error,
) -> io::Error {
    let _ = child.kill().await;
    let status = child.wait().await.ok();
    let mut detail = String::new();
    if let Some(stderr) = stderr {
        let _ = stderr.read_to_string(&mut detail).await;
    }
    let detail = detail.trim();
    if detail.is_empty() {
        match status {
            Some(status) => io::Error::other(format!("{error}; vision encoder exited: {status}")),
            None => error,
        }
    } else {
        io::Error::other(format!("{error}: {detail}"))
    }
}

async fn encoder_status_error(
    status: std::process::ExitStatus,
    stderr: Option<&mut tokio::process::ChildStderr>,
) -> io::Error {
    let mut detail = String::new();
    if let Some(stderr) = stderr {
        let _ = stderr.read_to_string(&mut detail).await;
    }
    let detail = detail.trim();
    if detail.is_empty() {
        io::Error::other(format!("vision encoder exited: {status}"))
    } else {
        io::Error::other(format!("vision encoder exited: {status}: {detail}"))
    }
}

pub fn gpu1_free_mib() -> Option<u64> {
    let output = std::process::Command::new("nvidia-smi")
        .args([
            "--id=1",
            "--query-gpu=memory.free",
            "--format=csv,noheader,nounits",
        ])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    String::from_utf8(output.stdout)
        .ok()?
        .trim()
        .parse()
        .ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dimensions_and_validation() {
        assert_eq!(resize(1, 1, MAX_PIXELS), Ok((256, 256)));
        assert_eq!(resize(8192, 8192, MAX_PIXELS), Ok((4096, 4096)));
        assert_eq!(resize(8192, 8192, 2097152), Ok((1440, 1440)));
        assert_eq!(resize(528, 512, MAX_PIXELS), Ok((512, 512)));
        for dims in [(0, 1), (201, 1), (9000, 9000), (u32::MAX, 2)] {
            assert!(resize(dims.0, dims.1, MAX_PIXELS).is_err());
        }
        for url in [
            "https://example.com/a.png",
            "data:image/png;base64,!!!",
            "data:image/jpeg;base64,YWJj",
            "data:image/gif;base64,YWJj",
        ] {
            assert!(decode(url, &[]).is_err());
        }
    }

    #[tokio::test]
    async fn on_demand_encoder_frames_multiple_grids() {
        use crate::qwen::Profile;
        for (profile, bytes) in [
            (Profile::Qwen, 4096),
            (Profile::FlashNext, 5120),
            (Profile::FlashNext512K, 5120),
            (Profile::FlashNextQ4, 5120),
        ] {
            let mut command = Command::new("python3");
            command
                .args([
                    "-c",
                    r#"
import sys,struct
for i,(w,h) in enumerate([(64,32),(32,96)]):
    assert sys.stdin.buffer.read(8) == struct.pack('<II',w,h)
    assert sys.stdin.buffer.read(w*h*3) == bytes(w*h*3)
    sys.stdout.buffer.write(bytes([i+1])*(w*h//1024*int(sys.argv[1])))
    sys.stdout.buffer.flush()
assert sys.stdin.buffer.read() == b''
"#,
                ])
                .arg(bytes.to_string())
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .kill_on_drop(true);
            let frame = encode(
                &mut command,
                &[RgbImage::new(64, 32), RgbImage::new(32, 96)],
                profile,
            )
            .await
            .unwrap();
            let mut expected = [2u32, 1, 2]
                .into_iter()
                .flat_map(u32::to_le_bytes)
                .collect::<Vec<_>>();
            expected.extend(vec![1; 2 * bytes]);
            expected.extend(3u32.to_le_bytes());
            expected.extend(1u32.to_le_bytes());
            expected.extend(vec![2; 3 * bytes]);
            assert_eq!(frame, expected);
        }
    }
}
