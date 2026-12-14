use std::path::{Path, PathBuf};

#[derive(Clone, Debug, PartialEq)]
pub struct BittySettings {
    pub data_dir: PathBuf,
    pub models_dir: PathBuf,
    pub default_model: String,
    pub api_host: String,
    pub auto_pull: bool,
    pub auto_start_node: bool,
    pub default_temperature: f32,
    pub default_num_predict: u32,
    pub default_num_ctx: u32,
    pub iroh_relays: String,
    pub cluster_mode: String,
    pub active_cluster: String,
}

impl BittySettings {
    pub fn load(data_dir: PathBuf) -> Self {
        let mut settings = Self::defaults(data_dir);
        let path = settings.path();
        if let Ok(contents) = std::fs::read_to_string(path) {
            for line in contents.lines() {
                let Some((key, value)) = parse_assignment(line) else {
                    continue;
                };
                settings.set_value(key, &value);
            }
        }
        settings
    }

    pub fn defaults(data_dir: PathBuf) -> Self {
        let models_dir = data_dir.join("models");
        Self {
            data_dir,
            models_dir,
            default_model: "qwen4-35b-a3b".into(),
            api_host: "127.0.0.1:11435".into(),
            auto_pull: true,
            auto_start_node: true,
            default_temperature: 0.7,
            default_num_predict: 128,
            default_num_ctx: 2048,
            iroh_relays: "public".into(),
            cluster_mode: "private".into(),
            active_cluster: String::new(),
        }
    }

    pub fn path(&self) -> PathBuf {
        self.data_dir.join("config.toml")
    }

    /// Writes the settings beside and renames them over the file: another bitty command that
    /// reads them at the same moment never finds the file empty, takes the defaults and
    /// writes those back, which forgot the active cluster.
    pub fn save(&self) -> std::io::Result<()> {
        std::fs::create_dir_all(&self.data_dir)?;
        let path = self.path();
        let text = self.to_toml();
        if std::fs::read_to_string(&path).is_ok_and(|old| old == text) {
            return Ok(());
        }
        let mut beside = path.as_os_str().to_owned();
        beside.push(format!(".{}.new", std::process::id()));
        let beside = std::path::PathBuf::from(beside);
        std::fs::write(&beside, text)?;
        // on Windows a reader holding the file open makes the rename fail for a moment
        let mut tries = 0;
        loop {
            match std::fs::rename(&beside, &path) {
                Ok(()) => return Ok(()),
                Err(_) if tries < 20 => {
                    tries += 1;
                    std::thread::sleep(std::time::Duration::from_millis(25));
                }
                Err(err) => {
                    let _ = std::fs::remove_file(&beside);
                    return Err(err);
                }
            }
        }
    }

    pub fn get(&self, key: &str) -> Option<String> {
        match key {
            "data_dir" => Some(self.data_dir.display().to_string()),
            "models_dir" => Some(self.models_dir.display().to_string()),
            "default_model" => Some(self.default_model.clone()),
            "api_host" => Some(self.api_host.clone()),
            "auto_pull" => Some(self.auto_pull.to_string()),
            "auto_start_node" => Some(self.auto_start_node.to_string()),
            "default_temperature" => Some(self.default_temperature.to_string()),
            "default_num_predict" => Some(self.default_num_predict.to_string()),
            "default_num_ctx" => Some(self.default_num_ctx.to_string()),
            "iroh_relays" => Some(self.iroh_relays.clone()),
            "cluster_mode" => Some(self.cluster_mode.clone()),
            "active_cluster" => Some(self.active_cluster.clone()),
            _ => None,
        }
    }

    pub fn set_value(&mut self, key: &str, value: &str) -> bool {
        match key {
            "data_dir" => self.data_dir = PathBuf::from(value),
            "models_dir" => self.models_dir = PathBuf::from(value),
            "default_model" => self.default_model = value.into(),
            "api_host" => self.api_host = value.into(),
            "auto_pull" => self.auto_pull = parse_bool(value),
            "auto_start_node" => self.auto_start_node = parse_bool(value),
            "default_temperature" => {
                self.default_temperature = value.parse().unwrap_or(self.default_temperature)
            }
            "default_num_predict" => {
                self.default_num_predict = value.parse().unwrap_or(self.default_num_predict)
            }
            "default_num_ctx" => {
                self.default_num_ctx = value.parse().unwrap_or(self.default_num_ctx)
            }
            "iroh_relays" => self.iroh_relays = value.into(),
            "cluster_mode" => self.cluster_mode = value.into(),
            "active_cluster" => self.active_cluster = value.into(),
            _ => return false,
        }
        true
    }

    pub fn to_toml(&self) -> String {
        format!(
            "data_dir = \"{}\"\nmodels_dir = \"{}\"\ndefault_model = \"{}\"\napi_host = \"{}\"\nauto_pull = {}\nauto_start_node = {}\ndefault_temperature = {}\ndefault_num_predict = {}\ndefault_num_ctx = {}\niroh_relays = \"{}\"\ncluster_mode = \"{}\"\nactive_cluster = \"{}\"\n",
            escape(&self.data_dir.display().to_string()),
            escape(&self.models_dir.display().to_string()),
            escape(&self.default_model),
            escape(&self.api_host),
            self.auto_pull,
            self.auto_start_node,
            self.default_temperature,
            self.default_num_predict,
            self.default_num_ctx,
            escape(&self.iroh_relays),
            escape(&self.cluster_mode),
            escape(&self.active_cluster)
        )
    }
}

pub fn parse_assignment(line: &str) -> Option<(&str, String)> {
    let line = line.trim();
    if line.is_empty() || line.starts_with('#') || line.starts_with('[') {
        return None;
    }
    let (key, value) = line.split_once('=')?;
    Some((key.trim(), unquote(value.trim())))
}

/// The value as it was before `escape` and the quotes around it.
///
/// Builds before this one took the quotes away and left the escapes, so every save doubled
/// the backslashes of a Windows path until the path was too long to start a program with.
/// Runs of backslashes left by that are brought back to one; the two that open a network
/// path stay.
pub fn unquote(value: &str) -> String {
    let Some(inner) = value
        .strip_prefix('"')
        .and_then(|value| value.strip_suffix('"'))
    else {
        return value.to_string();
    };
    let mut plain = String::with_capacity(inner.len());
    let mut chars = inner.chars();
    while let Some(ch) = chars.next() {
        match ch {
            '\\' => plain.push(chars.next().unwrap_or('\\')),
            other => plain.push(other),
        }
    }
    let network_path = plain.starts_with("\\\\");
    let mut repaired = String::with_capacity(plain.len());
    for ch in plain.chars() {
        if ch == '\\' && repaired.ends_with('\\') && !(network_path && repaired.len() == 1) {
            continue;
        }
        repaired.push(ch);
    }
    repaired
}

fn parse_bool(value: &str) -> bool {
    matches!(value, "true" | "1" | "yes" | "on")
}

fn escape(value: &str) -> String {
    value.replace('\\', "\\\\").replace('"', "\\\"")
}

pub fn ensure_parent(path: &Path) -> std::io::Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn settings_set_and_get_values() {
        let mut settings = BittySettings::defaults(PathBuf::from("/tmp/bitty"));
        assert!(settings.set_value("default_temperature", "0.2"));
        assert_eq!(settings.get("default_temperature").as_deref(), Some("0.2"));
    }

    #[test]
    fn a_windows_path_is_the_same_after_many_saves() {
        let path = r"C:\Users\utente microsoft\.bitty";
        let mut settings = BittySettings::defaults(PathBuf::from(path));
        for _ in 0..5 {
            let mut read = BittySettings::defaults(PathBuf::from("elsewhere"));
            for line in settings.to_toml().lines() {
                let (key, value) = parse_assignment(line).unwrap();
                read.set_value(key, &value);
            }
            settings = read;
        }
        assert_eq!(settings.data_dir, PathBuf::from(path));
    }

    #[test]
    fn a_path_doubled_by_an_older_build_is_repaired() {
        assert_eq!(
            unquote(r#""C:\\\\\\\\Users\\\\\\\\me\\\\\\\\.bitty""#),
            r"C:\Users\me\.bitty"
        );
        assert_eq!(unquote(r#""\\\\server\\share""#), r"\\server\share");
        assert_eq!(unquote(r#""say \"hi\"""#), r#"say "hi""#);
        assert_eq!(unquote("12"), "12");
    }

    #[test]
    fn a_command_reading_while_another_saves_keeps_the_active_cluster() {
        let dir = std::env::temp_dir().join(format!("bitty-settings-{}", std::process::id()));
        let mut settings = BittySettings::defaults(dir.clone());
        settings.active_cluster = "iroh://example".into();
        settings.save().unwrap();
        let writer = {
            let dir = dir.clone();
            std::thread::spawn(move || {
                for round in 0..300 {
                    let mut settings = BittySettings::load(dir.clone());
                    settings.default_num_predict = 100 + round % 2;
                    settings.save().unwrap();
                }
            })
        };
        for _ in 0..300 {
            assert_eq!(
                BittySettings::load(dir.clone()).active_cluster,
                "iroh://example"
            );
        }
        writer.join().unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
