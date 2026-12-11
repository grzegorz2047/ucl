//! The few `MicrosoftGame.Config` settings UCL uses (game manifest in the game folder):
//! the persistent local storage quota and the title memory mode (the title sees the PC's
//! processors, so SMT does not matter). Plain text search –
//! the file is small XML and only these elements matter.

use std::path::Path;

#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct Manifest {
    /// `<PersistentLocalStorage><SizeMB>`
    pub pls_mb: Option<u64>,
    /// `<XboxAnacondaTitleMemory>` / `<XboxLockhartTitleMemory>`: "Standard" or "Advanced"
    pub anaconda_memory: Option<String>,
    pub lockhart_memory: Option<String>,
    /// `<TitleId>` (hex)
    pub title_id: Option<String>,
    /// `<Resources><Resource Language="..."/>`: declared package locales in manifest order
    pub languages: Vec<String>,
}

fn element<'a>(xml: &'a str, name: &str) -> Option<&'a str> {
    let open = format!("<{name}");
    let mut from = 0;
    while let Some(i) = xml[from..].find(&open).map(|i| from + i) {
        let after = i + open.len();
        let Some(next) = xml[after..].chars().next() else { break };
        if next == '>' || next.is_whitespace() {
            let gt = xml[after..].find('>')?;
            if !xml[after..after + gt].trim_end().ends_with('/') {
                let body = after + gt + 1;
                let end = xml[body..].find(&format!("</{name}>"))?;
                return Some(xml[body..body + end].trim());
            }
        }
        from = after;
    }
    None
}

pub fn parse(xml: &str) -> Manifest {
    let pls = element(xml, "PersistentLocalStorage").and_then(|section| element(section, "SizeMB"));
    let languages = element(xml, "Resources")
        .map(|section| {
            crate::launcher::xml_attrs(section, "Resource", "Language")
                .into_iter()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .collect()
        })
        .unwrap_or_default();
    Manifest {
        pls_mb: pls.and_then(|v| v.parse().ok()),
        anaconda_memory: element(xml, "XboxAnacondaTitleMemory").map(str::to_string),
        lockhart_memory: element(xml, "XboxLockhartTitleMemory").map(str::to_string),
        title_id: element(xml, "TitleId").map(str::to_string),
        languages,
    }
}

/// `MicrosoftGame.Config` of a game folder (None: no manifest).
pub fn load(game_root: &Path) -> Option<Manifest> {
    let p = std::fs::read_dir(game_root).ok()?.flatten().map(|e| e.path()).find(|p| p.file_name().is_some_and(|n| n.eq_ignore_ascii_case("MicrosoftGame.Config")))?;
    let raw = std::fs::read(p).ok()?;
    // the launcher's decoding: UTF-8, or UTF-16 with its BOM; comments removed
    let text = crate::launcher::decode_game_config(&raw)?;
    Some(parse(&text))
}

#[cfg(test)]
mod tests;
