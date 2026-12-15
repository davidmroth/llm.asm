use base64::{Engine, engine::general_purpose::STANDARD};
use image::{ImageFormat, ImageReader, Limits, RgbImage, imageops};
use std::{
    env,
    io::{self, Cursor},
    process::Stdio,
};
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    process::{Child, Command},
};

const MAX_PIXELS: u32 = 16_777_216;

fn resize(w: u32, h: u32) -> Result<(u32, u32), &'static str> {
    if w.min(h) == 0
        || w.max(h) > 65536
        || w.max(h) > 200 * w.min(h)
        || u64::from(w) * u64::from(h) > 4 * u64::from(MAX_PIXELS)
    {
        return Err("invalid image dimensions");
    }
    let round = |n| ((n as f64 / 32.).round_ties_even() as u32).max(1) * 32;
    let area = round(w) * round(h);
    let scale = (f64::from(area.clamp(65536, MAX_PIXELS)) / f64::from(w * h)).sqrt();
    let side = |n| {
        let units = f64::from(n) * scale / 32.;
        if area < 65536 {
            units.ceil() as u32 * 32
        } else if area > MAX_PIXELS {
            units.floor() as u32 * 32
        } else {
            round(n)
        }
    };
    Ok((side(w), side(h)))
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
    let (rw, rh) = resize(w, h)?;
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

pub fn start() -> io::Result<Option<Child>> {
    match (
        env::var_os("QWEN4_VISION_BIN"),
        env::var_os("QWEN4_VISION_WEIGHTS"),
    ) {
        (None, None) => Ok(None),
        (Some(bin), Some(weights)) if !bin.is_empty() && !weights.is_empty() => Command::new(bin)
            .arg(weights)
            .env_remove("API_KEY")
            .process_group(0)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .kill_on_drop(true)
            .spawn()
            .map(Some),
        _ => Err(io::Error::other(
            "set both QWEN4_VISION_BIN and QWEN4_VISION_WEIGHTS or neither",
        )),
    }
}

pub async fn encode(child: &mut Child, images: &[RgbImage]) -> io::Result<Vec<u8>> {
    let input = child.stdin.as_mut().unwrap();
    let output = child.stdout.as_mut().unwrap();
    let mut frame = (images.len() as u32).to_le_bytes().to_vec();
    for image in images {
        let (w, h) = image.dimensions();
        input.write_u32_le(w).await?;
        input.write_u32_le(h).await?;
        input.write_all(image.as_raw()).await?;
        frame.extend((h / 32).to_le_bytes());
        frame.extend((w / 32).to_le_bytes());
        let offset = frame.len();
        frame.resize(offset + (w * h / 1024) as usize * 2048 * 2, 0);
        output.read_exact(&mut frame[offset..]).await?;
    }
    Ok(frame)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dimensions_and_validation() {
        assert_eq!(resize(1, 1), Ok((256, 256)));
        assert_eq!(resize(8192, 8192), Ok((4096, 4096)));
        assert_eq!(resize(528, 512), Ok((512, 512)));
        for dims in [(0, 1), (201, 1), (9000, 9000), (u32::MAX, 2)] {
            assert!(resize(dims.0, dims.1).is_err());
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
    async fn persistent_encoder_frames_multiple_grids() {
        let mut child = Command::new("python3")
            .args([
                "-c",
                r#"
import sys,struct
for i,(w,h) in enumerate([(64,32),(32,96)]):
    assert sys.stdin.buffer.read(8) == struct.pack('<II',w,h)
    assert sys.stdin.buffer.read(w*h*3) == bytes(w*h*3)
    sys.stdout.buffer.write(bytes([i+1])*(w*h*4))
    sys.stdout.buffer.flush()
"#,
            ])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .kill_on_drop(true)
            .spawn()
            .unwrap();
        let frame = encode(&mut child, &[RgbImage::new(64, 32), RgbImage::new(32, 96)])
            .await
            .unwrap();
        assert!(child.wait().await.unwrap().success());
        let mut expected = [2u32, 1, 2]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect::<Vec<_>>();
        expected.extend(vec![1; 8192]);
        expected.extend(3u32.to_le_bytes());
        expected.extend(1u32.to_le_bytes());
        expected.extend(vec![2; 12288]);
        assert_eq!(frame, expected);
    }
}
