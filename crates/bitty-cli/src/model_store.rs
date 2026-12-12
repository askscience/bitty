use crate::settings::{ensure_parent, parse_assignment, BittySettings};
use std::path::{Path, PathBuf};

const BUILTIN_REGISTRY: &str = include_str!("../../../models/registry.toml");

#[derive(Clone, Debug, Default, PartialEq)]
pub struct ModelSpec {
    pub name: String,
    pub tag: String,
    pub display_name: String,
    pub backend: String,
    pub quantization: String,
    pub filename: String,
    pub layers: u32,
    pub url: String,
    pub source: String,
    pub temperature: f32,
    pub num_predict: u32,
    pub num_ctx: u32,
    pub path: Option<PathBuf>,
    /// A small model with the same vocabulary: on the leader it guesses the next tokens.
    pub draft_filename: String,
    pub draft_url: String,
    /// Lower quantizations of the same model: their file, where it is published, and the size
    /// of its weights against the file above. The leader gives them to the slower nodes.
    pub q3_filename: String,
    pub q3_url: String,
    pub q3_ratio: f64,
    pub q2_filename: String,
    pub q2_url: String,
    pub q2_ratio: f64,
}

impl ModelSpec {
    pub fn id(&self) -> String {
        if self.tag.is_empty() || self.tag == "latest" {
            self.name.clone()
        } else {
            format!("{}:{}", self.name, self.tag)
        }
    }

    pub fn model_dir(&self, settings: &BittySettings) -> PathBuf {
        settings
            .models_dir
            .join(&self.name)
            .join(if self.tag.is_empty() {
                "latest"
            } else {
                &self.tag
            })
    }

    pub fn model_path(&self, settings: &BittySettings) -> PathBuf {
        self.path
            .clone()
            .unwrap_or_else(|| self.model_dir(settings).join(&self.filename))
    }

    pub fn manifest_path(&self, settings: &BittySettings) -> PathBuf {
        self.model_dir(settings).join("manifest.toml")
    }

    pub fn to_manifest(&self, model_path: &Path) -> String {
        format!(
            "name = \"{}\"\ntag = \"{}\"\ndisplay_name = \"{}\"\nbackend = \"{}\"\nquantization = \"{}\"\nfilename = \"{}\"\nlayers = {}\nurl = \"{}\"\nsource = \"{}\"\ntemperature = {}\nnum_predict = {}\nnum_ctx = {}\npath = \"{}\"\n",
            esc(&self.name),
            esc(if self.tag.is_empty() { "latest" } else { &self.tag }),
            esc(&self.display_name),
            esc(&self.backend),
            esc(&self.quantization),
            esc(&self.filename),
            self.layers,
            esc(&self.url),
            esc(&self.source),
            self.temperature,
            self.num_predict,
            self.num_ctx,
            esc(&model_path.display().to_string())
        )
    }
}

pub fn registry_models() -> Vec<ModelSpec> {
    parse_registry(BUILTIN_REGISTRY)
}

pub fn find_registry_model(name: &str) -> Option<ModelSpec> {
    let (model, tag) = split_model_tag(name);
    registry_models()
        .into_iter()
        .find(|spec| spec.name == model && (tag.is_none() || tag == Some(spec.tag.as_str())))
}

pub fn installed_models(settings: &BittySettings) -> Vec<ModelSpec> {
    let mut specs = Vec::new();
    let Ok(names) = std::fs::read_dir(&settings.models_dir) else {
        return specs;
    };
    for name in names.flatten() {
        let Ok(tags) = std::fs::read_dir(name.path()) else {
            continue;
        };
        for tag in tags.flatten() {
            let manifest = tag.path().join("manifest.toml");
            if let Ok(contents) = std::fs::read_to_string(manifest) {
                specs.push(parse_manifest(&contents));
            }
        }
    }
    specs
}

pub fn resolve_model(settings: &BittySettings, name_or_path: &str) -> Option<ModelSpec> {
    let path = PathBuf::from(name_or_path);
    if path.exists() {
        return Some(ModelSpec {
            name: path
                .file_stem()
                .and_then(|name| name.to_str())
                .unwrap_or("local-model")
                .into(),
            tag: "local".into(),
            display_name: "Local GGUF model".into(),
            backend: "llama-cpp".into(),
            quantization: "q4_k_m".into(),
            filename: path
                .file_name()
                .and_then(|name| name.to_str())
                .unwrap_or("model.gguf")
                .into(),
            layers: 40,
            temperature: settings.default_temperature,
            num_predict: settings.default_num_predict,
            num_ctx: settings.default_num_ctx,
            path: Some(path),
            ..Default::default()
        });
    }
    installed_models(settings)
        .into_iter()
        .find(|spec| spec.id() == name_or_path || spec.name == name_or_path)
        .or_else(|| find_registry_model(name_or_path))
}

pub fn pull_model(
    settings: &BittySettings,
    model: &str,
) -> Result<ModelSpec, Box<dyn std::error::Error>> {
    let spec = find_registry_model(model).ok_or_else(|| format!("unknown model: {model}"))?;
    let model_path = spec.model_path(settings);
    ensure_parent(&model_path)?;
    if model_path.exists() {
        write_manifest(settings, &spec, &model_path)?;
        return Ok(spec);
    }
    if spec.url.is_empty() {
        return Err(format!("model {} has no download URL", spec.id()).into());
    }
    // a model in several files comes as all of them, side by side
    let paths = bitty_model::split_parts(&model_path.to_string_lossy());
    let urls = bitty_model::split_parts(&spec.url);
    for (path, url) in paths.iter().zip(&urls).rev() {
        if Path::new(path).exists() {
            continue;
        }
        let status = std::process::Command::new("curl")
            .arg("-L")
            .arg("--fail")
            .arg("--progress-bar")
            .arg("-o")
            .arg(path)
            .arg(url)
            .status()?;
        if !status.success() {
            return Err(format!("download failed for {}", spec.id()).into());
        }
    }
    write_manifest(settings, &spec, &model_path)?;
    Ok(spec)
}

/// The registry entry of a model, for what a manifest written by an older bitty does not say.
fn registry_entry(spec: &ModelSpec) -> Option<ModelSpec> {
    find_registry_model(&spec.id()).or_else(|| find_registry_model(&spec.name))
}

/// The lower quantizations a model has, with the size of their weights against its file: what
/// the leader may give to slower nodes. `BITTY_LOW_QUANT=off` on the leader gives none.
pub fn low_quantizations(
    settings: &BittySettings,
    model: &str,
) -> Vec<(bitty_protocol::Quantization, f64)> {
    if std::env::var("BITTY_LOW_QUANT").is_ok_and(|value| value.trim() == "off") {
        return Vec::new();
    }
    let Some(spec) = network_name(settings, model)
        .and_then(|name| find_registry_model(&name))
        .or_else(|| resolve_model(settings, model).and_then(|spec| registry_entry(&spec)))
    else {
        return Vec::new();
    };
    let mut found = Vec::new();
    for (quantization, url, ratio) in [
        (
            bitty_protocol::Quantization::Q3,
            &spec.q3_url,
            spec.q3_ratio,
        ),
        (
            bitty_protocol::Quantization::Q2,
            &spec.q2_url,
            spec.q2_ratio,
        ),
    ] {
        if !url.is_empty() && ratio > 0.0 && ratio < 1.0 {
            found.push((quantization, ratio));
        }
    }
    found
}

/// The model in a quantization the leader asked for: the entry itself for the quantization of
/// its file (`fp16` and `q4` mean that one), the published file of a lower one otherwise.
/// `None` when the model has no such file.
fn quantized_spec(
    spec: &ModelSpec,
    quantization: bitty_protocol::Quantization,
) -> Option<ModelSpec> {
    use bitty_protocol::Quantization;
    let entry = registry_entry(spec);
    let (filename, url) = match quantization {
        Quantization::Fp16 | Quantization::Q4 => return Some(spec.clone()),
        Quantization::Q3 => {
            let entry = entry?;
            (entry.q3_filename, entry.q3_url)
        }
        Quantization::Q2 => {
            let entry = entry?;
            (entry.q2_filename, entry.q2_url)
        }
    };
    if filename.is_empty() || url.is_empty() {
        return None;
    }
    Some(ModelSpec {
        filename,
        url,
        quantization: quantization.as_str().into(),
        path: None,
        ..spec.clone()
    })
}

/// Where the stage file for layers `[start, end)` of a model lives.
pub fn stage_path(settings: &BittySettings, spec: &ModelSpec, start: u32, end: u32) -> PathBuf {
    let stem = Path::new(&spec.filename)
        .file_stem()
        .and_then(|stem| stem.to_str())
        .unwrap_or("model");
    spec.model_dir(settings)
        .join("stages")
        .join(format!("{stem}.layers-{start}-{end}.gguf"))
}

/// The model a stage comes from: a registry name, a local GGUF or an http(s) URL.
fn stage_spec(settings: &BittySettings, model: &str) -> Result<(ModelSpec, bool), String> {
    let is_url = model.starts_with("https://") || model.starts_with("http://");
    if !is_url {
        return resolve_model(settings, model)
            .map(|spec| (spec, false))
            .ok_or_else(|| format!("unknown model: {model}"));
    }
    let filename = model
        .split(['?', '#'])
        .next()
        .and_then(|path| path.rsplit('/').next())
        .filter(|name| !name.is_empty())
        .unwrap_or("model.gguf");
    let spec = ModelSpec {
        name: Path::new(filename)
            .file_stem()
            .and_then(|stem| stem.to_str())
            .unwrap_or("model")
            .into(),
        tag: "remote".into(),
        filename: filename.into(),
        url: model.into(),
        ..Default::default()
    };
    Ok((spec, true))
}

/// Fetches only the layers `[start, end)` of a model into a stage file.
///
/// `model` is a registry name, a local GGUF or an http(s) URL. A whole copy already on disk is
/// used as the source, otherwise the tensors come from the model URL with range requests.
/// The range `0..0` gives the vocabulary file: the metadata and no weights.
pub fn pull_stage(
    settings: &BittySettings,
    model: &str,
    start: u32,
    end: u32,
    output: Option<&Path>,
    cancel: Option<bitty_model::CancelCheck>,
) -> Result<(PathBuf, bitty_model::StageFileReport), Box<dyn std::error::Error>> {
    let (spec, is_url) = stage_spec(settings, model)?;
    pull_stage_of(settings, &spec, is_url, start, end, output, cancel)
}

/// [`pull_stage`] for a model already resolved.
fn pull_stage_of(
    settings: &BittySettings,
    spec: &ModelSpec,
    is_url: bool,
    start: u32,
    end: u32,
    output: Option<&Path>,
    cancel: Option<bitty_model::CancelCheck>,
) -> Result<(PathBuf, bitty_model::StageFileReport), Box<dyn std::error::Error>> {
    let spec = spec.clone();
    let dest = match output {
        Some(path) => path.to_path_buf(),
        None => stage_path(settings, &spec, start, end),
    };
    ensure_parent(&dest)?;
    let whole = spec.model_path(settings);
    let report = if !is_url && whole.exists() {
        // a model in several files: the others sit next to the first one (a file that only
        // has the name of a first part is taken alone)
        let parts: Vec<bitty_model::FileSource> =
            bitty_model::split_parts(&whole.to_string_lossy())
                .into_iter()
                .filter(|part| Path::new(part).exists())
                .map(bitty_model::FileSource::new)
                .collect();
        let sources: Vec<&dyn bitty_model::ByteSource> = parts
            .iter()
            .map(|part| part as &dyn bitty_model::ByteSource)
            .collect();
        bitty_model::write_stage_file_from(&sources, start, end, &dest)?
    } else if let Some(wider) = wider_stage(settings, &spec, start, end, &dest) {
        eprintln!(
            "bitty: layers {start}..{end} are taken from {}",
            wider.display()
        );
        bitty_model::write_stage_file(&bitty_model::FileSource::new(wider), start, end, &dest)?
    } else if spec.url.is_empty() {
        return Err(format!("model {} has no download URL", spec.id()).into());
    } else {
        let parts: Vec<bitty_model::HttpSource> = bitty_model::split_parts(&spec.url)
            .into_iter()
            .map(|url| bitty_model::HttpSource::new(url).with_cancel(cancel.clone()))
            .collect();
        let sources: Vec<&dyn bitty_model::ByteSource> = parts
            .iter()
            .map(|part| part as &dyn bitty_model::ByteSource)
            .collect();
        bitty_model::write_stage_file_from(&sources, start, end, &dest)?
    };
    Ok((dest, report))
}

/// A final stage file cut before the MTP head needed the token embeddings: it has the head
/// and not them. Such a file runs, but its head cannot guess; it is cut again.
fn stage_lacks_head_embeddings(path: &Path) -> bool {
    bitty_model::parse_gguf_file(path).is_ok_and(|header| {
        header
            .tensors
            .iter()
            .any(|tensor| tensor.name.contains(".nextn."))
            && !header
                .tensors
                .iter()
                .any(|tensor| tensor.name == "token_embd.weight")
    })
}

/// The layers `[start, end)` named by a stage file, whole or still coming.
fn stage_range(name: &str) -> Option<(u32, u32)> {
    name.strip_suffix(".gguf")
        .and_then(|name| name.rsplit_once(".layers-"))
        .and_then(|(_, range)| range.split_once('-'))
        .and_then(|(start, end)| Some((start.parse().ok()?, end.parse().ok()?)))
}

/// A finished stage file on disk that holds all of `[start, end)` and more: the smallest one.
/// Layers this machine already has are cut out of it and not fetched again.
fn wider_stage(
    settings: &BittySettings,
    spec: &ModelSpec,
    start: u32,
    end: u32,
    dest: &Path,
) -> Option<PathBuf> {
    if start >= end {
        return None;
    }
    // only stage files of the same file: the stages of another quantization share the folder
    let stem = Path::new(&spec.filename)
        .file_stem()
        .and_then(|stem| stem.to_str())
        .unwrap_or("model")
        .to_string();
    std::fs::read_dir(spec.model_dir(settings).join("stages"))
        .ok()?
        .flatten()
        .map(|entry| entry.path())
        .filter(|path| path != dest)
        .filter_map(|path| {
            let name = path.file_name()?.to_str()?;
            let (file, _) = name.rsplit_once(".layers-")?;
            if file != stem {
                return None;
            }
            let (from, to) = stage_range(name)?;
            (from <= start && end <= to && !stage_lacks_head_embeddings(&path))
                .then_some((to - from, path))
        })
        .min()
        .map(|(_, path)| path)
}

/// The stage file for `[start, end)`, fetched only when it is not on disk yet.
pub fn ensure_stage(
    settings: &BittySettings,
    model: &str,
    start: u32,
    end: u32,
    cancel: Option<bitty_model::CancelCheck>,
) -> Result<PathBuf, String> {
    ensure_stage_in(
        settings,
        model,
        start,
        end,
        bitty_protocol::Quantization::Fp16,
        cancel,
    )
}

/// [`ensure_stage`] in the quantization the leader asked for. A model without a file of that
/// quantization gives the stage of its own file, and says so.
pub fn ensure_stage_in(
    settings: &BittySettings,
    model: &str,
    start: u32,
    end: u32,
    quantization: bitty_protocol::Quantization,
    cancel: Option<bitty_model::CancelCheck>,
) -> Result<PathBuf, String> {
    let (base, is_url) = stage_spec(settings, model)?;
    let (spec, is_url) = match quantized_spec(&base, quantization) {
        Some(spec) if spec.filename != base.filename => (spec, false),
        Some(spec) => (spec, is_url),
        None => {
            eprintln!(
                "bitty: {} has no {} file: layers {start}..{end} come from {}",
                base.id(),
                quantization.as_str(),
                base.filename
            );
            (base, is_url)
        }
    };
    let dest = stage_path(settings, &spec, start, end);
    if dest.is_file() {
        if !stage_lacks_head_embeddings(&dest) {
            return Ok(dest);
        }
        eprintln!(
            "bitty: layers {start}..{end} of {} lack the token embeddings of the MTP head: they are fetched again",
            spec.id()
        );
        let _ = std::fs::remove_file(&dest);
    }
    eprintln!(
        "bitty: fetching layers {start}..{end} of {} from {}",
        spec.id(),
        spec.filename
    );
    let mut fetched = pull_stage_of(settings, &spec, is_url, start, end, None, cancel.clone());
    let no_space = |err: &Box<dyn std::error::Error>| {
        matches!(
            err.downcast_ref::<bitty_model::StageFileError>(),
            Some(bitty_model::StageFileError::NoSpace { .. })
        )
    };
    // Layers of an older plan are of no use once the plan has changed: they make room first.
    if fetched.as_ref().is_err_and(no_space) && remove_other_stages(settings, &spec, &dest) > 0 {
        fetched = pull_stage_of(settings, &spec, is_url, start, end, None, cancel);
    }
    let (dest, report) = fetched.map_err(|err| {
        eprintln!("bitty: layers {start}..{end} not fetched: {err}");
        err.to_string()
    })?;
    eprintln!(
        "bitty: layers {start}..{end} ready, {} MiB in {}",
        report.bytes / (1024 * 1024),
        dest.display()
    );
    Ok(dest)
}

/// The stage files of a model other than `keep` and the vocabulary, with their sizes.
fn other_stages(settings: &BittySettings, spec: &ModelSpec, keep: &Path) -> Vec<(PathBuf, u64)> {
    let vocabulary = stage_path(settings, spec, 0, 0);
    let Ok(entries) = std::fs::read_dir(spec.model_dir(settings).join("stages")) else {
        return Vec::new();
    };
    entries
        .flatten()
        .map(|entry| entry.path())
        // the partial file of `keep` is a download that goes on, not an older plan
        .filter(|path| path != keep && path != &vocabulary && path.with_extension("") != keep)
        .filter(|path| {
            path.extension()
                .is_some_and(|extension| extension == "gguf" || extension == "partial")
        })
        .filter_map(|path| {
            let len = std::fs::metadata(&path).ok()?.len();
            Some((path, len))
        })
        .collect()
}

/// Deletes the stage files of other layer ranges. Returns how many went.
fn remove_other_stages(settings: &BittySettings, spec: &ModelSpec, keep: &Path) -> usize {
    other_stages(settings, spec, keep)
        .into_iter()
        .filter(|(path, len)| {
            let removed = std::fs::remove_file(path).is_ok();
            if removed {
                eprintln!(
                    "bitty: removed {} ({} MiB) to make room",
                    path.display(),
                    len / (1024 * 1024)
                );
            }
            removed
        })
        .count()
}

/// The disk a node can use for the layers of a model, in MB: what is free plus the layers of
/// older plans, which go when room is needed. `None` when the node holds the whole model or the
/// disk cannot be read.
pub fn disk_for_stages_mb(settings: &BittySettings, model: &str) -> Option<u64> {
    if whole_model_path(settings, model).is_some() {
        return None;
    }
    let (spec, _) = stage_spec(settings, model).ok()?;
    let dir = spec.model_dir(settings).join("stages");
    let free = bitty_model::usable_disk_bytes(&dir)?;
    let held: u64 = other_stages(settings, &spec, Path::new(""))
        .iter()
        .map(|(_, len)| len)
        .sum();
    Some((free + held) / (1024 * 1024))
}

/// The model as any node of the network can fetch it: its name in the registry, also when
/// it was given as the path of the installed file, or the URL of a GGUF. `None` for a file
/// of this machine alone.
pub fn network_name(settings: &BittySettings, model: &str) -> Option<String> {
    if model.starts_with("https://") || model.starts_with("http://") {
        return Some(model.into());
    }
    let name = match Path::new(model).strip_prefix(&settings.models_dir) {
        Ok(inside) => inside
            .components()
            .next()?
            .as_os_str()
            .to_str()?
            .to_string(),
        Err(_) => model.to_string(),
    };
    find_registry_model(&name)
        .filter(|spec| !spec.url.is_empty())
        .map(|spec| spec.name)
}

/// The name of a model that lies in the store of this machine, whether the registry still
/// lists it or not. `None` for a file anywhere else.
pub fn stored_name(settings: &BittySettings, model: &str) -> Option<String> {
    let inside = Path::new(model).strip_prefix(&settings.models_dir).ok()?;
    Some(
        inside
            .components()
            .next()?
            .as_os_str()
            .to_str()?
            .to_string(),
    )
}

/// How long a partial file may lie untouched before it counts as a download given up.
const STALE_PARTIAL: std::time::Duration = std::time::Duration::from_secs(180);

/// What a node holds of a model and what it is still fetching, in words: the leader logs it,
/// so the state of a far machine can be read without going there.
pub fn holdings(settings: &BittySettings, model: &str) -> String {
    if whole_model_path(settings, model).is_some() {
        return "holds the whole model".into();
    }
    let Ok((spec, _)) = stage_spec(settings, model) else {
        return String::new();
    };
    let Ok(entries) = std::fs::read_dir(spec.model_dir(settings).join("stages")) else {
        return "holds no layers".into();
    };
    let mut parts = Vec::new();
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        let (name, partial) = match name.strip_suffix(".partial") {
            Some(name) => (name, true),
            None => (name.as_str(), false),
        };
        let Some((start, end)) = stage_range(name) else {
            continue;
        };
        // the stage with no layers holds the embeddings and the head only
        if start == end {
            continue;
        }
        // On Windows the entry of a directory listing keeps the size and the time of a file
        // from before it was opened for writing: a download looks empty and given up.
        let meta = std::fs::metadata(entry.path()).ok();
        let mb = meta.as_ref().map_or(0, |meta| meta.len()) / (1024 * 1024);
        // a partial file nothing has written to for minutes is a download that was given up,
        // for example when the plan changed: it is not what the node is doing now
        let stale = partial
            && meta
                .and_then(|meta| meta.modified().ok())
                .and_then(|modified| modified.elapsed().ok())
                .is_some_and(|age| age > STALE_PARTIAL);
        parts.push((start, partial, end, mb, stale));
    }
    if parts.is_empty() {
        return "holds no layers".into();
    }
    parts.sort();
    parts
        .iter()
        .map(|(start, partial, end, mb, stale)| {
            if *stale {
                format!("stopped fetching {start}..{end} at {mb} MiB")
            } else if *partial {
                format!("fetching {start}..{end}, {mb} MiB so far")
            } else {
                format!("holds {start}..{end}")
            }
        })
        .collect::<Vec<_>>()
        .join("; ")
}

/// Whether a node can fetch stage files of this model: it is in the registry or it is a URL.
pub fn has_stage_source(settings: &BittySettings, model: &str) -> bool {
    stage_spec(settings, model).is_ok_and(|(spec, _)| !spec.url.is_empty())
}

/// The draft model of a model: where its file is kept and where it comes from.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DraftFile {
    pub path: PathBuf,
    pub url: String,
}

impl DraftFile {
    /// Downloads the file. A download that was cut goes on from where it stopped.
    pub fn fetch(&self) -> Result<(), String> {
        if self.url.is_empty() {
            return Err(format!("{} is not there", self.path.display()));
        }
        ensure_parent(&self.path).map_err(|err| err.to_string())?;
        let mut part = self.path.clone().into_os_string();
        part.push(".part");
        let status = std::process::Command::new("curl")
            .args(["-L", "--fail", "--silent", "--show-error", "--retry", "5"])
            .args(["-C", "-", "-o"])
            .arg(&part)
            .arg(&self.url)
            .status()
            .map_err(|err| format!("curl: {err}"))?;
        if !status.success() {
            return Err(format!("download failed: {}", self.url));
        }
        std::fs::rename(&part, &self.path).map_err(|err| err.to_string())
    }
}

/// The draft model the leader of `model` uses, if there is one: the file named by
/// `BITTY_DRAFT_MODEL`, otherwise the one of the registry, kept next to the model.
/// `BITTY_DRAFT_MODEL=off` gives none.
pub fn draft_model(settings: &BittySettings, model: &str) -> Option<DraftFile> {
    if let Some(path) = std::env::var_os("BITTY_DRAFT_MODEL").filter(|path| !path.is_empty()) {
        return (path != "off").then(|| DraftFile {
            path: PathBuf::from(path),
            url: String::new(),
        });
    }
    // the leader may have been started with the path of the installed file: it is the same
    // model as its name
    let named = network_name(settings, model);
    let (spec, is_url) = stage_spec(settings, named.as_deref().unwrap_or(model)).ok()?;
    if is_url {
        return None;
    }
    // a model installed by an older build has a manifest without the draft
    let spec = if spec.draft_filename.is_empty() {
        find_registry_model(&spec.name).filter(|known| !known.draft_filename.is_empty())?
    } else {
        spec
    };
    Some(DraftFile {
        path: spec.model_dir(settings).join(&spec.draft_filename),
        url: spec.draft_url,
    })
}

pub fn whole_model_path(settings: &BittySettings, model: &str) -> Option<PathBuf> {
    let direct = Path::new(model);
    if direct.is_file() {
        return Some(direct.to_path_buf());
    }
    let (spec, is_url) = stage_spec(settings, model).ok()?;
    let path = spec.model_path(settings);
    (!is_url && path.is_file()).then_some(path)
}

pub fn write_manifest(
    settings: &BittySettings,
    spec: &ModelSpec,
    model_path: &Path,
) -> std::io::Result<()> {
    let manifest = spec.manifest_path(settings);
    ensure_parent(&manifest)?;
    std::fs::write(manifest, spec.to_manifest(model_path))
}

pub fn remove_model(settings: &BittySettings, model: &str) -> std::io::Result<()> {
    if let Some(spec) = installed_models(settings)
        .into_iter()
        .find(|spec| spec.id() == model || spec.name == model)
    {
        std::fs::remove_dir_all(spec.model_dir(settings))?;
    }
    Ok(())
}

pub fn copy_model(settings: &BittySettings, source: &str, dest: &str) -> std::io::Result<()> {
    let Some(mut spec) = resolve_model(settings, source) else {
        return Err(std::io::Error::new(
            std::io::ErrorKind::NotFound,
            "source model not found",
        ));
    };
    let source_path = spec.model_path(settings);
    spec.name = dest.into();
    spec.tag = "latest".into();
    spec.path = Some(source_path.clone());
    write_manifest(settings, &spec, &source_path)
}

pub fn parse_registry(contents: &str) -> Vec<ModelSpec> {
    let mut models = Vec::new();
    let mut current = ModelSpec::default();
    let mut in_model = false;
    for line in contents.lines() {
        let line = line.trim();
        if line == "[[model]]" {
            if in_model {
                models.push(current);
            }
            current = ModelSpec::default();
            current.tag = "latest".into();
            in_model = true;
            continue;
        }
        if let Some((key, value)) = parse_assignment(line) {
            set_spec_value(&mut current, key, &value);
        }
    }
    if in_model {
        models.push(current);
    }
    models
}

pub fn parse_manifest(contents: &str) -> ModelSpec {
    let mut spec = ModelSpec::default();
    for line in contents.lines() {
        if let Some((key, value)) = parse_assignment(line) {
            set_spec_value(&mut spec, key, &value);
        }
    }
    spec
}

fn set_spec_value(spec: &mut ModelSpec, key: &str, value: &str) {
    match key {
        "name" => spec.name = value.into(),
        "tag" => spec.tag = value.into(),
        "display_name" => spec.display_name = value.into(),
        "backend" => spec.backend = value.into(),
        "quantization" => spec.quantization = value.into(),
        "filename" => spec.filename = value.into(),
        "layers" => spec.layers = value.parse().unwrap_or_default(),
        "url" => spec.url = value.into(),
        "source" => spec.source = value.into(),
        "temperature" => spec.temperature = value.parse().unwrap_or(0.7),
        "num_predict" => spec.num_predict = value.parse().unwrap_or(128),
        "num_ctx" => spec.num_ctx = value.parse().unwrap_or(2048),
        "path" => spec.path = Some(PathBuf::from(value)),
        "draft_filename" => spec.draft_filename = value.into(),
        "draft_url" => spec.draft_url = value.into(),
        "q3_filename" => spec.q3_filename = value.into(),
        "q3_url" => spec.q3_url = value.into(),
        "q3_ratio" => spec.q3_ratio = value.parse().unwrap_or(0.0),
        "q2_filename" => spec.q2_filename = value.into(),
        "q2_url" => spec.q2_url = value.into(),
        "q2_ratio" => spec.q2_ratio = value.parse().unwrap_or(0.0),
        _ => {}
    }
}

fn split_model_tag(name: &str) -> (&str, Option<&str>) {
    name.split_once(':')
        .map(|(name, tag)| (name, Some(tag)))
        .unwrap_or((name, None))
}

fn esc(value: &str) -> String {
    value.replace('\\', "\\\\").replace('"', "\\\"")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clean_keeps_the_stage_in_use_and_the_vocabulary() {
        let dir = std::env::temp_dir().join(format!("bitty-clean-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let mut settings = BittySettings::defaults(dir.clone());
        settings.models_dir = dir.clone();
        let model = find_registry_model("qwen4-35b-a3b").unwrap();
        let in_use = stage_path(&settings, &model, 20, 30);
        let old = stage_path(&settings, &model, 10, 34);
        let vocabulary = stage_path(&settings, &model, 0, 0);
        let other_model = dir.join("another/latest/stages/x.layers-0-5.gguf");
        let whole = model.model_dir(&settings).join(&model.filename);
        for path in [&in_use, &old, &vocabulary, &other_model, &whole] {
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, b"x").unwrap();
        }

        // no layers loaded yet: only other models lose their stages
        clean_stages(&settings, "qwen4-35b-a3b", None);
        assert!(old.exists() && in_use.exists() && !other_model.exists());

        let report = clean_stages(&settings, "qwen4-35b-a3b", Some(&in_use));
        assert!(report.starts_with("removed 1 stage files"), "{report}");
        assert!(!old.exists());
        assert!(in_use.exists() && vocabulary.exists() && whole.exists());
        assert!(files_report(&settings).contains("3 files"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn registry_contains_qwen() {
        let model = find_registry_model("qwen4-35b-a3b").unwrap();
        assert_eq!(
            model.filename,
            "Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
        );
    }

    #[test]
    fn the_registry_names_the_lower_quantizations() {
        use bitty_protocol::Quantization;
        let model = find_registry_model("qwen4-35b-a3b").unwrap();
        let q2 = quantized_spec(&model, Quantization::Q2).unwrap();
        assert_eq!(q2.filename, "Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf");
        assert!(q2
            .url
            .ends_with("/UD-Q2_K_XL/Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf"));
        assert_eq!(q2.name, model.name);
        let q3 = quantized_spec(&model, Quantization::Q3).unwrap();
        assert_eq!(q3.filename, "Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf");
        assert_eq!(quantized_spec(&model, Quantization::Fp16).unwrap(), model);
        // a model without lower files has none
        let small = ModelSpec {
            name: "local".into(),
            filename: "local.gguf".into(),
            ..Default::default()
        };
        assert!(quantized_spec(&small, Quantization::Q2).is_none());
    }

    #[test]
    fn a_stage_of_another_quantization_is_never_cut_from() {
        let dir = std::env::temp_dir().join(format!("bitty-stages-{}", std::process::id()));
        let mut settings = BittySettings::defaults(dir.clone());
        settings.models_dir = dir.clone();
        let model = find_registry_model("qwen4-35b-a3b").unwrap();
        let q2 = quantized_spec(&model, bitty_protocol::Quantization::Q2).unwrap();
        let wide = stage_path(&settings, &model, 10, 40);
        std::fs::create_dir_all(wide.parent().unwrap()).unwrap();
        std::fs::write(&wide, b"q4 layers").unwrap();
        let dest = stage_path(&settings, &q2, 20, 30);
        assert_ne!(dest, stage_path(&settings, &model, 20, 30));
        // the Q4 file holds 20..30, but not in Q2
        assert_eq!(wider_stage(&settings, &q2, 20, 30, &dest), None);
        let q4_dest = stage_path(&settings, &model, 20, 30);
        assert_eq!(wider_stage(&settings, &model, 20, 30, &q4_dest), Some(wide));
        std::fs::remove_dir_all(&dir).unwrap();
    }
}

/// Every file in the model store of this machine with its size, and the free disk: what a
/// node tells the leader when it is asked for its files.
pub fn files_report(settings: &BittySettings) -> String {
    let mut files = Vec::new();
    collect_files(&settings.models_dir, &mut files);
    files.sort();
    let mut report = format!("models {}\n", settings.models_dir.display());
    match bitty_model::usable_disk_bytes(&settings.models_dir) {
        Some(free) => report.push_str(&format!("free disk {} MiB\n", free / MIB)),
        None => report.push_str("free disk unknown\n"),
    }
    let total: u64 = files.iter().map(|(_, len)| len).sum();
    report.push_str(&format!("{} files, {} MiB\n", files.len(), total / MIB));
    for (path, len) in files {
        let shown = path
            .strip_prefix(&settings.models_dir)
            .unwrap_or(&path)
            .display();
        report.push_str(&format!("{:>8} MiB  {shown}\n", len / MIB));
    }
    report
}

const MIB: u64 = 1024 * 1024;

fn collect_files(dir: &Path, files: &mut Vec<(PathBuf, u64)>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        match entry.metadata() {
            Ok(meta) if meta.is_dir() => collect_files(&path, files),
            Ok(meta) => files.push((path, meta.len())),
            Err(_) => {}
        }
    }
}

/// Removes the stage files this node does not use: every stage of another model, and of
/// `model` every stage but `keep` (the one its engine runs on), its vocabulary and a download
/// still going on. Whole model files stay. Without `keep` the stages of `model` stay too:
/// the node has no layers yet, and the leader may be about to give it some of them.
pub fn clean_stages(settings: &BittySettings, model: &str, keep: Option<&Path>) -> String {
    let own = stage_spec(settings, model)
        .ok()
        .map(|(spec, _)| (spec.model_dir(settings).join("stages"), spec));
    let mut stage_dirs = Vec::new();
    find_stage_dirs(&settings.models_dir, &mut stage_dirs);
    let mut removed = Vec::new();
    let mut kept = 0usize;
    for dir in stage_dirs {
        let is_own = own.as_ref().is_some_and(|(own_dir, _)| *own_dir == dir);
        let Ok(entries) = std::fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            let Ok(meta) = entry.metadata() else {
                continue;
            };
            if meta.is_dir() {
                continue;
            }
            if is_own {
                let (_, spec) = own.as_ref().expect("own stage dir");
                let vocabulary = stage_path(settings, spec, 0, 0);
                let fresh_partial = path.extension().is_some_and(|ext| ext == "partial")
                    && meta
                        .modified()
                        .ok()
                        .and_then(|modified| modified.elapsed().ok())
                        .is_some_and(|age| age < STALE_PARTIAL);
                let in_use =
                    keep.is_none_or(|keep| path == keep || path.with_extension("") == keep);
                if path == vocabulary || fresh_partial || in_use {
                    kept += 1;
                    continue;
                }
            }
            if std::fs::remove_file(&path).is_ok() {
                removed.push((path, meta.len()));
            }
        }
        if !is_own {
            let _ = std::fs::remove_dir(&dir);
        }
    }
    let freed: u64 = removed.iter().map(|(_, len)| len).sum();
    let mut report = format!(
        "removed {} stage files, {} MiB; kept {kept}\n",
        removed.len(),
        freed / MIB
    );
    if keep.is_none() {
        report.push_str("no layers loaded yet: the stages of the model in use were left alone\n");
    }
    for (path, len) in removed {
        report.push_str(&format!("{:>8} MiB  {}\n", len / MIB, path.display()));
    }
    report
}

fn find_stage_dirs(dir: &Path, found: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        if entry.metadata().is_ok_and(|meta| meta.is_dir()) {
            let path = entry.path();
            if path.file_name().is_some_and(|name| name == "stages") {
                found.push(path);
            } else {
                find_stage_dirs(&path, found);
            }
        }
    }
}
