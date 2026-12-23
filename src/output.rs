//! Writers for the usual Whisper output formats: txt, srt, vtt, tsv, json.

use std::fs;
use std::path::{Path, PathBuf};

#[derive(Clone, Debug)]
pub struct Segment {
    pub start_ms: i64,
    pub end_ms: i64,
    pub text: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Formats {
    pub txt: bool,
    pub srt: bool,
    pub vtt: bool,
    pub tsv: bool,
    pub json: bool,
}

impl Formats {
    pub fn any(&self) -> bool {
        self.txt || self.srt || self.vtt || self.tsv || self.json
    }
}

fn fmt_ts(ms: i64, sep: char) -> String {
    let ms = ms.max(0);
    let h = ms / 3_600_000;
    let m = (ms / 60_000) % 60;
    let s = (ms / 1000) % 60;
    let r = ms % 1000;
    format!("{h:02}:{m:02}:{s:02}{sep}{r:03}")
}

pub fn to_txt(segs: &[Segment]) -> String {
    let mut s = String::new();
    for seg in segs {
        s.push_str(seg.text.trim());
        s.push('\n');
    }
    s
}

pub fn to_srt(segs: &[Segment]) -> String {
    let mut s = String::new();
    for (i, seg) in segs.iter().enumerate() {
        s.push_str(&format!(
            "{}\n{} --> {}\n{}\n\n",
            i + 1,
            fmt_ts(seg.start_ms, ','),
            fmt_ts(seg.end_ms, ','),
            seg.text.trim()
        ));
    }
    s
}

pub fn to_vtt(segs: &[Segment]) -> String {
    let mut s = String::from("WEBVTT\n\n");
    for seg in segs {
        s.push_str(&format!(
            "{} --> {}\n{}\n\n",
            fmt_ts(seg.start_ms, '.'),
            fmt_ts(seg.end_ms, '.'),
            seg.text.trim()
        ));
    }
    s
}

pub fn to_tsv(segs: &[Segment]) -> String {
    let mut s = String::from("start\tend\ttext\n");
    for seg in segs {
        let text = seg.text.trim().replace('\t', " ").replace('\n', " ");
        s.push_str(&format!("{}\t{}\t{}\n", seg.start_ms, seg.end_ms, text));
    }
    s
}

pub fn to_json(segs: &[Segment], language: &str) -> String {
    let full: String = segs.iter().map(|s| s.text.trim()).collect::<Vec<_>>().join(" ");
    let segments: Vec<serde_json::Value> = segs
        .iter()
        .enumerate()
        .map(|(i, s)| {
            serde_json::json!({
                "id": i,
                "start": s.start_ms as f64 / 1000.0,
                "end": s.end_ms as f64 / 1000.0,
                "text": s.text.trim(),
            })
        })
        .collect();
    serde_json::to_string_pretty(&serde_json::json!({
        "text": full,
        "segments": segments,
        "language": language,
    }))
    .unwrap_or_default()
}

/// Write the selected formats as `<out_dir>/<stem>.<ext>`. Returns the files written.
pub fn write_all(
    formats: Formats,
    out_dir: &Path,
    stem: &str,
    segs: &[Segment],
    language: &str,
) -> Result<Vec<PathBuf>, String> {
    fs::create_dir_all(out_dir).map_err(|e| format!("Cannot create output folder: {e}"))?;
    let mut written = Vec::new();
    let mut put = |ext: &str, content: String| -> Result<(), String> {
        let p = out_dir.join(format!("{stem}.{ext}"));
        fs::write(&p, content).map_err(|e| format!("Cannot write {}: {e}", p.display()))?;
        written.push(p);
        Ok(())
    };
    if formats.txt {
        put("txt", to_txt(segs))?;
    }
    if formats.srt {
        put("srt", to_srt(segs))?;
    }
    if formats.vtt {
        put("vtt", to_vtt(segs))?;
    }
    if formats.tsv {
        put("tsv", to_tsv(segs))?;
    }
    if formats.json {
        put("json", to_json(segs, language))?;
    }
    Ok(written)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> Vec<Segment> {
        vec![
            Segment { start_ms: 0, end_ms: 2500, text: " Ciao a tutti.".into() },
            Segment { start_ms: 3_723_004, end_ms: 3_725_000, text: "Seconda\tfrase".into() },
        ]
    }

    #[test]
    fn timestamps() {
        assert_eq!(fmt_ts(0, ','), "00:00:00,000");
        assert_eq!(fmt_ts(3_723_004, '.'), "01:02:03.004");
        assert_eq!(fmt_ts(-5, '.'), "00:00:00.000");
    }

    #[test]
    fn srt_format() {
        let s = to_srt(&sample());
        assert!(s.starts_with("1\n00:00:00,000 --> 00:00:02,500\nCiao a tutti.\n\n2\n"));
        assert!(s.contains("01:02:03,004 --> 01:02:05,000"));
    }

    #[test]
    fn vtt_format() {
        let s = to_vtt(&sample());
        assert!(s.starts_with("WEBVTT\n\n00:00:00.000 --> 00:00:02.500\n"));
    }

    #[test]
    fn tsv_and_txt() {
        let t = to_tsv(&sample());
        assert_eq!(t.lines().next().unwrap(), "start\tend\ttext");
        assert!(t.contains("3723004\t3725000\tSeconda frase"));
        assert_eq!(to_txt(&sample()), "Ciao a tutti.\nSeconda\tfrase\n");
    }

    #[test]
    fn json_roundtrip() {
        let j = to_json(&sample(), "it");
        let v: serde_json::Value = serde_json::from_str(&j).unwrap();
        assert_eq!(v["language"], "it");
        assert_eq!(v["segments"].as_array().unwrap().len(), 2);
        assert_eq!(v["segments"][1]["start"], 3723.004);
        assert_eq!(v["text"], "Ciao a tutti. Seconda\tfrase");
    }

    #[test]
    fn write_files() {
        let dir = std::env::temp_dir().join("whisper_gui_test_out");
        let _ = fs::remove_dir_all(&dir);
        let f = Formats { txt: true, srt: true, vtt: false, tsv: false, json: true };
        let files = write_all(f, &dir, "demo", &sample(), "it").unwrap();
        assert_eq!(files.len(), 3);
        assert!(dir.join("demo.srt").exists());
        assert!(!dir.join("demo.vtt").exists());
        let _ = fs::remove_dir_all(&dir);
    }
}
