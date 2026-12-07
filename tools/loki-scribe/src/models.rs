//! Model files: GGUF language models and their vision projectors (mmproj), found locally or downloaded.
//!
//! A model is named by (first match wins):
//!   * a path to a `.gguf` file (a split model: its first part, `NAME-00001-of-0000N.gguf`; the others are found
//!     beside it);
//!   * a Hugging Face style `publisher/repo/file.gguf` (also LM Studio's on-disk layout; `file` may sit in a quant
//!     folder, `publisher/repo/UD-Q3_K_XL/file.gguf`): looked up as that relative path in every model folder, else
//!     downloaded from huggingface.co/publisher/repo (every part of a split model);
//!   * `publisher/repo:QUANT` (llama.cpp's `-hf` form, e.g. `unsloth/Qwen4-35B-A3B-GGUF:UD-Q3_K_XL`): that quant of
//!     the repo, locally or downloaded;
//!   * `publisher/repo`: the repo's Q4_K_M file (or its only model file), locally or downloaded;
//!   * a bare name such as `qwen3.8-27b-uncensored`: the model folder or file whose name contains it (case-insensitive).
//! Model folders: next to the binary, its `models/`, `$LOKI_MODELS` (a path list), `./models`, and LM Studio's
//! (`~/.lmstudio/models`, `~/.cache/lm-studio/models`). A folder holding no model file itself is searched one level
//! down (repos that keep each quant in its own folder).
//! The vision projector is `--mmproj`, else the `mmproj*.gguf` beside the model or in the folder above it (a quant
//! folder's repo), F16 preferred.
use anyhow::{bail, ensure, Context, Result};
use std::path::{Path, PathBuf};

/// The default model: Qwen3.8 27B, Q4_K_M with its BF16 vision projector.
pub const DEFAULT_MODEL: &str = "lmstudio-community/Qwen3.8-27B-GGUF/Qwen3.8-27B-Q4_K_M.gguf";

fn exe_dir() -> PathBuf {
    std::env::current_exe().ok().and_then(|e| e.parent().map(|d| d.to_path_buf())).unwrap_or_else(|| PathBuf::from("."))
}

fn home() -> Option<PathBuf> {
    std::env::var_os("USERPROFILE").or_else(|| std::env::var_os("HOME")).filter(|h| !h.is_empty()).map(PathBuf::from)
}

/// Folders searched for models, in order.
pub fn search_dirs() -> Vec<PathBuf> {
    let mut dirs: Vec<PathBuf> = Vec::new();
    let exe = exe_dir();
    dirs.push(exe.join("models"));
    dirs.push(exe.clone());
    if let Some(d) = std::env::var_os("LOKI_MODELS") {
        dirs.extend(std::env::split_paths(&d).filter(|p| !p.as_os_str().is_empty()));
    }
    dirs.push(PathBuf::from("models"));
    if let Some(h) = home() {
        dirs.push(h.join(".lmstudio").join("models"));
        dirs.push(h.join(".cache").join("lm-studio").join("models"));
    }
    let mut seen = std::collections::HashSet::new();
    dirs.retain(|d| seen.insert(d.clone()));
    dirs
}

/// Where missing files are downloaded: `$LOKI_MODELS_DOWNLOAD`, else `<binary dir>/models`.
fn download_dir() -> PathBuf {
    if let Some(d) = std::env::var_os("LOKI_MODELS_DOWNLOAD").filter(|d| !d.is_empty()) {
        return PathBuf::from(d);
    }
    exe_dir().join("models")
}

fn is_gguf(p: &Path) -> bool {
    p.extension().map(|e| e.eq_ignore_ascii_case("gguf")).unwrap_or(false)
}
fn is_mmproj(p: &Path) -> bool {
    p.file_name().map(|f| f.to_string_lossy().to_lowercase().contains("mmproj")).unwrap_or(false)
}

fn norm(s: &str) -> String {
    s.to_lowercase().chars().filter(|c| c.is_alphanumeric() || *c == '.').collect()
}

/// Part 2.. of a split model (`NAME-00002-of-00003.gguf`): never a model to open by itself.
fn is_split_tail(name: &str) -> bool {
    let re = regex::Regex::new(r"-(\d{5})-of-\d{5}\.gguf$").unwrap();
    re.captures(&name.to_lowercase()).map(|c| &c[1] != "00001").unwrap_or(false)
}

/// A file that can be opened as the language model.
fn is_model_file(p: &Path) -> bool {
    let name = p.file_name().map(|f| f.to_string_lossy().into_owned()).unwrap_or_default();
    // MTP heads (llama.cpp's speculative-decoding drafts) ship beside some models
    p.is_file() && is_gguf(p) && !is_mmproj(p) && !is_split_tail(&name) && !name.to_lowercase().starts_with("mtp-")
}

/// The language-model GGUF in a folder: Q4_K_M if several, else the largest (never an mmproj, an MTP head or a
/// split part > 1). A folder with none looks one level down (one folder per quant).
fn pick_in_dir(dir: &Path) -> Option<PathBuf> {
    pick_in_dir_q(dir, "q4_k_m")
}

fn pick_in_dir_q(dir: &Path, quant: &str) -> Option<PathBuf> {
    let quant = quant.to_lowercase();
    let entries: Vec<PathBuf> = std::fs::read_dir(dir).ok()?.filter_map(|e| e.ok()).map(|e| e.path()).collect();
    let mut files: Vec<PathBuf> = entries.iter().filter(|p| is_model_file(p)).cloned().collect();
    if files.is_empty() {
        for sub in entries.iter().filter(|p| p.is_dir()) {
            if let Ok(rd) = std::fs::read_dir(sub) {
                files.extend(rd.filter_map(|e| e.ok()).map(|e| e.path()).filter(|p| is_model_file(p)));
            }
        }
    }
    files.sort();
    let name_of = |p: &PathBuf| p.file_name().unwrap().to_string_lossy().to_lowercase();
    if let Some(q) = files.iter().find(|p| name_of(p).contains(&quant)) {
        return Some(q.clone());
    }
    files.into_iter().max_by_key(|p| std::fs::metadata(p).map(|m| m.len()).unwrap_or(0))
}

/// Split `publisher/repo:QUANT` into the repo spec and the quant (None for anything else, including drive letters).
fn split_quant(spec: &str) -> (String, Option<String>) {
    if let Some((repo, q)) = spec.rsplit_once(':') {
        let parts: Vec<&str> = repo.split(['/', '\\']).filter(|s| !s.is_empty()).collect();
        if parts.len() == 2 && !q.is_empty() && !q.contains(['/', '\\']) && !Path::new(repo).is_absolute() {
            return (repo.to_string(), Some(q.to_string()));
        }
    }
    (spec.to_string(), None)
}

/// Model folders (or files) up to three levels deep under the search dirs whose name contains `name`.
fn find_by_name(name: &str) -> Option<PathBuf> {
    let want = norm(name);
    if want.is_empty() {
        return None;
    }
    let mut best: Option<(usize, PathBuf)> = None;
    let visit = |p: &Path, best: &mut Option<(usize, PathBuf)>| {
        let f = norm(&p.file_name().unwrap_or_default().to_string_lossy());
        if f.contains(&want) {
            let cand = if p.is_dir() { pick_in_dir(p) } else if is_gguf(p) && !is_mmproj(p) { Some(p.to_path_buf()) } else { None };
            if let Some(c) = cand {
                // the closest name wins (shortest extra text)
                let extra = f.len() - want.len();
                if best.as_ref().map(|b: &(usize, PathBuf)| extra < b.0).unwrap_or(true) {
                    *best = Some((extra, c));
                }
            }
        }
    };
    for d in search_dirs() {
        let Ok(l1) = std::fs::read_dir(&d) else { continue };
        for e1 in l1.filter_map(|e| e.ok()) {
            let p1 = e1.path();
            visit(&p1, &mut best);
            if !p1.is_dir() {
                continue;
            }
            let Ok(l2) = std::fs::read_dir(&p1) else { continue };
            for e2 in l2.filter_map(|e| e.ok()) {
                let p2 = e2.path();
                visit(&p2, &mut best);
                if p2.is_dir() {
                    if let Ok(l3) = std::fs::read_dir(&p2) {
                        for e3 in l3.filter_map(|e| e.ok()) {
                            visit(&e3.path(), &mut best);
                        }
                    }
                }
            }
        }
        if best.is_some() {
            break;
        }
    }
    best.map(|b| b.1)
}

/// Resolve the language model.
pub fn resolve_model(spec: Option<&str>) -> Result<PathBuf> {
    let spec = spec.map(str::trim).filter(|s| !s.is_empty()).map(str::to_string).or_else(|| std::env::var("LOKI_SCRIBE_MODEL").ok().filter(|s| !s.trim().is_empty())).unwrap_or_else(|| DEFAULT_MODEL.to_string());
    let p = Path::new(&spec);
    if p.is_file() {
        return Ok(p.to_path_buf());
    }
    if p.is_dir() {
        return pick_in_dir(p).with_context(|| format!("no model .gguf in {}", p.display()));
    }
    let (spec, quant) = split_quant(&spec);
    let p = Path::new(&spec);
    let parts: Vec<&str> = spec.split(['/', '\\']).filter(|s| !s.is_empty()).collect();
    if parts.len() >= 2 && !p.is_absolute() {
        for d in search_dirs() {
            let cand = d.join(&spec);
            if cand.is_file() && quant.is_none() {
                return Ok(cand);
            }
            // a managed copy keeps the files flat in its folder ($LOKI_MODELS)
            if parts.len() > 2 && d.join(parts[parts.len() - 1]).is_file() {
                return Ok(d.join(parts[parts.len() - 1]));
            }
            if cand.is_dir() {
                let found = match &quant {
                    Some(q) => pick_in_dir_q(&cand, q).filter(|f| f.to_string_lossy().to_lowercase().contains(&q.to_lowercase())),
                    None => pick_in_dir(&cand),
                };
                if let Some(f) = found {
                    return Ok(f);
                }
            }
        }
        let repo = format!("{}/{}", parts[0], parts[1]);
        let file = if parts.len() > 2 { parts[2..].join("/") } else { pick_remote(&repo, false, quant.as_deref())? };
        let base = download_dir().join(parts[0]).join(parts[1]);
        let dest = base.join(&file);
        // a split model: every part, into the same folder
        let files: Vec<String> = match crate::gguf::split_parts(Path::new(&file)) {
            Some(ps) => ps.iter().map(|p| p.to_string_lossy().replace('\\', "/")).collect(),
            None => vec![file.clone()],
        };
        for f in &files {
            let d = base.join(f);
            if !d.is_file() {
                crate::info!("model {spec} not found locally; downloading {repo}/{f} from Hugging Face to {}", d.display());
                download(&format!("https://huggingface.co/{repo}/resolve/main/{f}"), &d)?;
            }
        }
        return Ok(dest);
    }
    if let Some(f) = find_by_name(&spec) {
        return Ok(f);
    }
    bail!(
        "model {spec:?} not found (searched {}); pass a .gguf path or a Hugging Face publisher/repo[/file.gguf]",
        search_dirs().iter().map(|d| d.display().to_string()).collect::<Vec<_>>().join(", ")
    )
}

/// The vision projector for `model`: explicit, else beside the model, else (for a downloaded model) from its repo.
/// None: a text-only model.
pub fn resolve_mmproj(explicit: Option<&str>, model: &Path) -> Result<Option<PathBuf>> {
    if let Some(e) = explicit.map(str::trim).filter(|s| !s.is_empty()) {
        if e.eq_ignore_ascii_case("none") {
            return Ok(None);
        }
        let p = Path::new(e);
        if p.is_file() {
            return Ok(Some(p.to_path_buf()));
        }
        let parts: Vec<&str> = e.split(['/', '\\']).filter(|s| !s.is_empty()).collect();
        if parts.len() >= 3 && !p.is_absolute() {
            for d in search_dirs() {
                if d.join(e).is_file() {
                    return Ok(Some(d.join(e)));
                }
            }
            let dest = download_dir().join(e);
            download(&format!("https://huggingface.co/{}/{}/resolve/main/{}", parts[0], parts[1], parts[2..].join("/")), &dest)?;
            return Ok(Some(dest));
        }
        bail!("--mmproj {e}: not found");
    }
    let rank = |p: &PathBuf| {
        let f = p.file_name().unwrap().to_string_lossy().to_lowercase();
        if f.contains("f16") && !f.contains("bf16") {
            0
        } else if f.contains("bf16") {
            1
        } else if f.contains("f32") {
            2
        } else {
            3
        }
    };
    // beside the model, then the folder above it (a repo keeping each quant in its own folder)
    let dir = model.parent().unwrap_or(Path::new("."));
    for d in [Some(dir), dir.parent()].into_iter().flatten() {
        let mut cands: Vec<PathBuf> = std::fs::read_dir(d).map(|rd| rd.filter_map(|e| e.ok()).map(|e| e.path()).filter(|p| p.is_file() && is_gguf(p) && is_mmproj(p)).collect()).unwrap_or_default();
        cands.sort();
        if let Some(p) = cands.iter().min_by_key(|p| rank(p)) {
            return Ok(Some(p.clone()));
        }
    }
    // a model downloaded into <download>/<publisher>/<repo>/[<quant>/]: fetch the repo's projector too
    if let (Some(model_dir), Ok(dl)) = (model.parent(), download_dir().canonicalize()) {
        if let Ok(rd) = model_dir.canonicalize() {
            if let Ok(rel) = rd.strip_prefix(&dl) {
                let parts: Vec<String> = rel.components().map(|c| c.as_os_str().to_string_lossy().into_owned()).collect();
                if parts.len() == 2 || parts.len() == 3 {
                    let repo = format!("{}/{}", parts[0], parts[1]);
                    let repo_dir = dl.join(&parts[0]).join(&parts[1]);
                    if let Ok(f) = pick_remote(&repo, true, None) {
                        let dest = repo_dir.join(&f);
                        crate::info!("downloading the vision projector {repo}/{f}");
                        download(&format!("https://huggingface.co/{repo}/resolve/main/{f}"), &dest)?;
                        return Ok(Some(dest));
                    }
                }
            }
        }
    }
    Ok(None)
}

/// Where a Qwen4 model's MTP draft head (speculative decoding) comes from.
#[derive(Clone, Debug, PartialEq)]
pub enum MtpSource {
    /// none: plain decoding
    Off,
    /// the model file's own MTP block, if it has one
    Own,
    /// a standalone mtp-*.gguf (e.g. unsloth's MTP/ folder: an updated head for the same weights)
    File(PathBuf),
}

impl MtpSource {
    pub fn key(&self) -> String {
        match self {
            MtpSource::Off => "off".into(),
            MtpSource::Own => "own".into(),
            MtpSource::File(p) => p.display().to_string(),
        }
    }
}

fn is_mtp_file(p: &Path) -> bool {
    p.is_file() && is_gguf(p) && p.file_name().map(|f| f.to_string_lossy().to_lowercase().starts_with("mtp-")).unwrap_or(false)
}

/// The MTP head for `model`: `explicit` (a file, `own` = the model's own block, `none`), else an mtp-*.gguf beside the
/// model, in an MTP folder there or one folder up (a repo keeping each quant in its own folder), Q8_0 first; else the
/// model's own block. Only Qwen4 models use it; the engine checks that it fits the model.
pub fn resolve_mtp(explicit: Option<&str>, model: &Path) -> Result<MtpSource> {
    if let Some(e) = explicit.map(str::trim).filter(|s| !s.is_empty()) {
        return Ok(match e.to_ascii_lowercase().as_str() {
            "none" | "off" => MtpSource::Off,
            "own" | "auto" => MtpSource::Own,
            _ => {
                let p = Path::new(e);
                ensure!(p.is_file(), "--mtp {e}: not found");
                MtpSource::File(p.to_path_buf())
            }
        });
    }
    let rank = |p: &PathBuf| {
        let f = p.file_name().unwrap().to_string_lossy().to_lowercase();
        ["q8_0", "q6_k", "q5_k", "q4_k"].iter().position(|q| f.contains(q)).unwrap_or(9)
    };
    let dir = model.parent().unwrap_or(Path::new("."));
    let mut dirs = vec![dir.to_path_buf(), dir.join("MTP")];
    if let Some(up) = dir.parent() {
        dirs.push(up.join("MTP"));
        dirs.push(up.to_path_buf());
    }
    for d in dirs {
        let mut cands: Vec<PathBuf> = std::fs::read_dir(&d).map(|rd| rd.filter_map(|e| e.ok()).map(|e| e.path()).filter(|p| is_mtp_file(p)).collect()).unwrap_or_default();
        cands.sort();
        if let Some(p) = cands.iter().min_by_key(|p| rank(p)) {
            return Ok(MtpSource::File(p.clone()));
        }
    }
    Ok(MtpSource::Own)
}

/// A file of a Hugging Face repo: the model (`mmproj` false; the `quant` asked for, else Q4_K_M or the next best;
/// the first part of a split model) or the F16/BF16 projector.
fn pick_remote(repo: &str, mmproj: bool, quant: Option<&str>) -> Result<String> {
    let url = format!("https://huggingface.co/api/models/{repo}");
    let resp = ureq::get(&url).call().with_context(|| format!("listing {repo} on Hugging Face"))?;
    let body: serde_json::Value = serde_json::from_reader(resp.into_reader())?;
    let files: Vec<String> = body.get("siblings").and_then(|s| s.as_array()).map(|a| a.iter().filter_map(|f| f.get("rfilename").and_then(|v| v.as_str()).map(str::to_string)).collect()).unwrap_or_default();
    choose_remote(repo, &files, mmproj, quant)
}

/// `pick_remote`'s choice among a repo's file names.
fn choose_remote(repo: &str, files: &[String], mmproj: bool, quant: Option<&str>) -> Result<String> {
    let base = |f: &str| f.rsplit('/').next().unwrap_or(f).to_lowercase();
    let ggufs: Vec<&String> = files.iter().filter(|f| f.to_lowercase().ends_with(".gguf") && f.to_lowercase().contains("mmproj") == mmproj && !is_split_tail(&base(f)) && !base(f).starts_with("mtp-")).collect();
    if let Some(q) = quant {
        let q = q.to_lowercase();
        // the quant as a whole tag: its folder's name, or the end of the file name (without a split suffix), and never
        // the tail of a longer tag (`Q3_K_XL` is not `UD-Q3_K_XL`)
        let split_re = regex::Regex::new(r"-\d{5}-of-\d{5}$").unwrap();
        let want = |f: &String| {
            let lf = f.to_lowercase();
            let folder = lf.rsplit_once('/').map(|(d, _)| d.rsplit('/').next().unwrap_or(d).to_string());
            if let Some(d) = folder.filter(|d| d.contains('_') || d.starts_with('q') || d.starts_with("ud") || d.starts_with("iq") || d.starts_with("bf") || d.starts_with('f')) {
                return d == q;
            }
            let stem = base(f).trim_end_matches(".gguf").to_string();
            let stem = split_re.replace(&stem, "").into_owned();
            stem.ends_with(&format!("-{q}")) && !stem.ends_with(&format!("-ud-{q}"))
        };
        return ggufs.iter().find(|f| want(f)).map(|f| (*f).clone()).with_context(|| format!("{repo} has no {} model file", q.to_uppercase()));
    }
    let pref: &[&str] = if mmproj { &["f16", "bf16", "f32"] } else { &["q4_k_m", "q5_k_m", "q6_k", "q8_0"] };
    for p in pref {
        if let Some(f) = ggufs.iter().find(|f| {
            let l = f.to_lowercase();
            l.contains(p) && !(mmproj && *p == "f16" && l.contains("bf16"))
        }) {
            return Ok((*f).clone());
        }
    }
    ggufs.first().map(|f| (*f).clone()).with_context(|| format!("{repo} has no {} .gguf", if mmproj { "mmproj" } else { "model" }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mtp_discovery() {
        let root = std::env::temp_dir().join(format!("loki-scribe-mtp-{}", std::process::id()));
        let touch = |p: &Path| {
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            std::fs::write(p, b"GGUF").unwrap();
        };
        // a repo with a quant folder and the heads one folder up in MTP/: Q8_0 over the others
        let repo = root.join("unsloth").join("Qwen4-35B-A3B-GGUF");
        let model = repo.join("UD-Q3_K_XL").join("Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf");
        touch(&model);
        touch(&repo.join("MTP").join("mtp-Qwen4-35B-A3B-Q4_K.gguf"));
        touch(&repo.join("MTP").join("mtp-Qwen4-35B-A3B-Q8_0.gguf"));
        assert_eq!(resolve_mtp(None, &model).unwrap(), MtpSource::File(repo.join("MTP").join("mtp-Qwen4-35B-A3B-Q8_0.gguf")));
        // one beside the model wins; none anywhere = the model's own block
        let other = root.join("pub").join("repo").join("m.gguf");
        touch(&other);
        assert_eq!(resolve_mtp(None, &other).unwrap(), MtpSource::Own);
        touch(&root.join("pub").join("repo").join("mtp-m-Q6_K.gguf"));
        assert_eq!(resolve_mtp(None, &other).unwrap(), MtpSource::File(root.join("pub").join("repo").join("mtp-m-Q6_K.gguf")));
        assert_eq!(resolve_mtp(Some("none"), &other).unwrap(), MtpSource::Off);
        assert_eq!(resolve_mtp(Some("own"), &other).unwrap(), MtpSource::Own);
        assert!(resolve_mtp(Some("missing.gguf"), &other).is_err());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn quant_suffix() {
        assert_eq!(split_quant("unsloth/Qwen4-35B-A3B-GGUF:UD-Q3_K_XL"), ("unsloth/Qwen4-35B-A3B-GGUF".into(), Some("UD-Q3_K_XL".into())));
        assert_eq!(split_quant("unsloth/Qwen4-35B-A3B-GGUF"), ("unsloth/Qwen4-35B-A3B-GGUF".into(), None));
        // drive letters and paths are never a quant
        assert_eq!(split_quant(r"C:\models\x.gguf").1, None);
        assert_eq!(split_quant("C:/models/x.gguf").1, None);
        assert_eq!(split_quant("a/b/c.gguf:Q4").1, None);
    }

    #[test]
    fn split_tails() {
        assert!(!is_split_tail("qwen4-35b-a3b-ud-q3_k_xl-00001-of-00002.gguf"));
        assert!(is_split_tail("qwen4-35b-a3b-ud-q3_k_xl-00002-of-00002.gguf"));
        assert!(!is_split_tail("qwen3.8-27b-q4_k_m.gguf"));
        let parts = crate::gguf::split_parts(Path::new("UD-Q3_K_XL/M-UD-Q3_K_XL-00001-of-00002.gguf")).unwrap();
        assert_eq!(parts, vec![PathBuf::from("UD-Q3_K_XL/M-UD-Q3_K_XL-00001-of-00002.gguf"), PathBuf::from("UD-Q3_K_XL/M-UD-Q3_K_XL-00002-of-00002.gguf")]);
        assert!(crate::gguf::split_parts(Path::new("model-Q4_K_M.gguf")).is_none());
    }

    #[test]
    fn remote_choice() {
        // part of unsloth/Qwen4-35B-A3B-GGUF's file list
        let files: Vec<String> = [
            "BF16/Qwen4-35B-A3B-BF16-00001-of-00003.gguf",
            "MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf",
            "Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf",
            "Q8_0/Qwen4-35B-A3B-Q8_0-00002-of-00002.gguf",
            "UD-Q3_K_XL/Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf",
            "UD-Q3_K_XL/Qwen4-35B-A3B-UD-Q3_K_XL-00002-of-00002.gguf",
            "UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf",
            "UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf",
            "engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file",
            "mmproj-BF16.gguf",
            "mmproj-F16.gguf",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        let r = "unsloth/Qwen4-35B-A3B-GGUF";
        assert_eq!(choose_remote(r, &files, false, Some("UD-Q3_K_XL")).unwrap(), "UD-Q3_K_XL/Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf");
        assert_eq!(choose_remote(r, &files, false, Some("q8_0")).unwrap(), "Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf");
        assert_eq!(choose_remote(r, &files, false, None).unwrap(), "UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf");
        assert_eq!(choose_remote(r, &files, true, None).unwrap(), "mmproj-F16.gguf");
        assert!(choose_remote(r, &files, false, Some("Q3_K_XL")).is_err(), "Q3_K_XL is not UD-Q3_K_XL");
    }
}

/// Download `url` to `dest`, resuming a partial `.part` file; one process at a time per file (a `.lock` beside it).
pub fn download(url: &str, dest: &Path) -> Result<()> {
    use std::io::{Read, Write};
    if let Some(dir) = dest.parent() {
        std::fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
    }
    let part = PathBuf::from(format!("{}.part", dest.display()));
    let lock = PathBuf::from(format!("{}.lock", dest.display()));
    struct Unlock(PathBuf);
    impl Drop for Unlock {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }
    let fresh = |p: &Path| std::fs::metadata(p).and_then(|m| m.modified()).map(|t| t.elapsed().map(|e| e.as_secs() < 120).unwrap_or(true)).unwrap_or(false);
    let mut announced = false;
    let _unlock = loop {
        match std::fs::OpenOptions::new().write(true).create_new(true).open(&lock) {
            Ok(_) => break Unlock(lock.clone()),
            Err(_) if dest.exists() => return Ok(()),
            Err(_) if !fresh(&part) && !fresh(&lock) => {
                let _ = std::fs::remove_file(&lock);
            }
            Err(_) => {
                if !announced {
                    eprintln!("  another process is downloading {}; waiting for it", dest.display());
                    announced = true;
                }
                std::thread::sleep(std::time::Duration::from_secs(5));
            }
        }
    };
    if dest.exists() {
        return Ok(());
    }
    let have = std::fs::metadata(&part).map(|m| m.len()).unwrap_or(0);
    let mut req = ureq::get(url);
    if have > 0 {
        req = req.set("Range", &format!("bytes={have}-"));
    }
    let resp = match req.call() {
        Ok(r) => r,
        Err(ureq::Error::Status(416, _)) => {
            std::fs::rename(&part, dest)?;
            return Ok(());
        }
        Err(e) => bail!("downloading {url}: {e}"),
    };
    let resumed = resp.status() == 206;
    let start = if resumed { have } else { 0 };
    let total = resp.header("Content-Length").and_then(|v| v.parse::<u64>().ok()).map(|n| n + start);
    let mut file = std::fs::OpenOptions::new().create(true).write(true).append(resumed).truncate(!resumed).open(&part)?;
    let mut reader = resp.into_reader();
    let (mut got, mut last_pct) = (start, u64::MAX);
    let mut buf = vec![0u8; 1 << 20];
    let name = dest.file_name().unwrap_or_default().to_string_lossy().into_owned();
    loop {
        let n = reader.read(&mut buf).with_context(|| format!("downloading {url} (re-run to resume)"))?;
        if n == 0 {
            break;
        }
        file.write_all(&buf[..n])?;
        got += n as u64;
        if let Some(t) = total.filter(|t| *t > 0) {
            let pct = got * 100 / t;
            if last_pct == u64::MAX || pct >= last_pct + 5 || got == t {
                last_pct = pct - pct % 5;
                // announced even with -q: large downloads are never silent (CONVENTIONS.md)
                eprintln!("  downloading {name}: {pct}% ({:.1}/{:.1} GB)", got as f64 / 1e9, t as f64 / 1e9);
            }
        }
    }
    file.flush()?;
    drop(file);
    if let Some(t) = total {
        let got = std::fs::metadata(&part)?.len();
        if got != t {
            bail!("download of {url} was truncated ({got}/{t} bytes); re-run to resume");
        }
    }
    std::fs::rename(&part, dest)?;
    Ok(())
}
