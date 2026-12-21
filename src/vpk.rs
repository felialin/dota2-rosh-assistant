//! Read-only Dota 2 Source 2 VPK & VTEX portrait extractor + hero_grid_config.json loader.
//! Extracts ALL official in-game top-bar hero portraits (all 128 heroes + ALL Arcana, Persona,
//! and Alternate Style portraits) and vertical Hero Grid selection portraits straight from
//! the user's local `pak01_dir.vpk` (100% static read-only file access, never touches game memory).

use crate::config::AppConfig;
use crate::heroes::HeroDb;
use crate::storage;
use image::{Rgba, RgbaImage};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;
use windows::core::PCWSTR;
use windows::Win32::System::Registry::{
    RegCloseKey, RegOpenKeyExW, RegQueryValueExW, HKEY, HKEY_CURRENT_USER, KEY_READ, REG_SZ,
};

#[derive(Debug, Clone, Serialize, Deserialize)]
struct VpkManifest {
    vpk_path: String,
    vpk_len: u64,
    vpk_mtime: u64,
    topbar_count: usize,
    selection_count: usize,
}

#[derive(Debug, Clone)]
pub struct VpkExtractSummary {
    #[allow(dead_code)]
    pub dota_dir: PathBuf,
    pub topbar_count: usize,
    pub selection_count: usize,
}

#[derive(Debug, Clone, Deserialize)]
pub struct CustomHeroGridFile {
    #[serde(default)]
    pub configs: Vec<CustomHeroGridConfig>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct CustomHeroGridConfig {
    pub config_name: String,
    #[serde(default)]
    pub categories: Vec<CustomHeroGridCategory>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct CustomHeroGridCategory {
    #[serde(default)]
    pub x_position: f32,
    #[serde(default)]
    pub y_position: f32,
    #[serde(default)]
    pub width: f32,
    #[serde(default)]
    pub height: f32,
    #[serde(default)]
    pub hero_ids: Vec<u32>,
}

fn read_registry_steam_path() -> Option<PathBuf> {
    let subkey: Vec<u16> = "Software\\Valve\\Steam\0".encode_utf16().collect();
    let value_name: Vec<u16> = "SteamPath\0".encode_utf16().collect();
    let mut hkey = HKEY::default();
    unsafe {
        if RegOpenKeyExW(
            HKEY_CURRENT_USER,
            PCWSTR(subkey.as_ptr()),
            Some(0),
            KEY_READ,
            &mut hkey,
        )
        .is_err()
        {
            return None;
        }
        let mut reg_type = REG_SZ;
        let mut buf = vec![0u8; 1024];
        let mut cb_data = buf.len() as u32;
        let res = RegQueryValueExW(
            hkey,
            PCWSTR(value_name.as_ptr()),
            None,
            Some(&mut reg_type),
            Some(buf.as_mut_ptr()),
            Some(&mut cb_data),
        );
        let _ = RegCloseKey(hkey);
        if res.is_err() || cb_data < 2 {
            return None;
        }
        let u16_len = (cb_data as usize) / 2;
        let wide: Vec<u16> = (0..u16_len)
            .map(|i| u16::from_le_bytes([buf[i * 2], buf[i * 2 + 1]]))
            .take_while(|&c| c != 0)
            .collect();
        let s = String::from_utf16_lossy(&wide).trim().to_string();
        if s.is_empty() {
            None
        } else {
            Some(PathBuf::from(s.replace('/', "\\")))
        }
    }
}

fn same_path(a: &Path, b: &Path) -> bool {
    a.to_string_lossy()
        .eq_ignore_ascii_case(&b.to_string_lossy())
}

/// Discovers the Steam installation directory and all Steam library roots.
pub fn find_steam_roots() -> (Option<PathBuf>, Vec<PathBuf>) {
    let mut roots: Vec<PathBuf> = Vec::new();
    let primary = read_registry_steam_path();
    if let Some(p) = &primary {
        roots.push(p.clone());
        let vdf = p.join("steamapps").join("libraryfolders.vdf");
        if let Ok(text) = fs::read_to_string(&vdf) {
            for line in text.lines() {
                let trimmed = line.trim();
                if let Some(rest) = trimmed.strip_prefix("\"path\"") {
                    let rest = rest.trim();
                    if let Some(s) = rest.strip_prefix('"').and_then(|x| x.strip_suffix('"')) {
                        let unescaped = s.replace("\\\\", "\\").replace('/', "\\");
                        let pb = PathBuf::from(unescaped);
                        if !roots.iter().any(|r| same_path(r, &pb)) {
                            roots.push(pb);
                        }
                    }
                }
            }
        }
    }
    for fallback in [
        "C:\\Program Files (x86)\\Steam",
        "C:\\Program Files\\Steam",
        "D:\\Steam",
        "D:\\SteamLibrary",
        "E:\\Steam",
        "E:\\SteamLibrary",
        "F:\\Steam",
        "F:\\SteamLibrary",
    ] {
        let pb = PathBuf::from(fallback);
        if pb.exists() && !roots.iter().any(|r| same_path(r, &pb)) {
            roots.push(pb);
        }
    }
    (primary, roots)
}

/// Returns `<SteamLib>\steamapps\common\dota 2 beta\game\dota` if found locally.
pub fn find_dota_dir() -> Option<PathBuf> {
    let (_, roots) = find_steam_roots();
    for root in roots {
        let dota = root
            .join("steamapps")
            .join("common")
            .join("dota 2 beta")
            .join("game")
            .join("dota");
        if dota.join("pak01_dir.vpk").exists() {
            return Some(dota);
        }
    }
    None
}

/// Loads all custom hero grid configs from `<Steam>\userdata\*\570\remote\cfg\hero_grid_config.json`
/// (most recently modified user folder first).
pub fn load_custom_hero_grids() -> Vec<CustomHeroGridConfig> {
    let (primary, roots) = find_steam_roots();
    let mut steam_dirs: Vec<PathBuf> = Vec::new();
    if let Some(p) = primary {
        steam_dirs.push(p);
    }
    for r in roots {
        if !steam_dirs.iter().any(|d| same_path(d, &r)) {
            steam_dirs.push(r);
        }
    }

    let mut files: Vec<(u64, PathBuf)> = Vec::new();
    for sdir in steam_dirs {
        let userdata = sdir.join("userdata");
        let Ok(entries) = fs::read_dir(&userdata) else {
            continue;
        };
        for ent in entries.flatten() {
            let p = ent
                .path()
                .join("570")
                .join("remote")
                .join("cfg")
                .join("hero_grid_config.json");
            if let Ok(meta) = fs::metadata(&p) {
                let mtime = meta
                    .modified()
                    .ok()
                    .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                    .map(|d| d.as_secs())
                    .unwrap_or(0);
                files.push((mtime, p));
            }
        }
    }
    files.sort_by_key(|file| std::cmp::Reverse(file.0));

    let mut out = Vec::new();
    for (_, path) in files {
        if let Ok(raw) = fs::read_to_string(&path) {
            let clean = raw.trim_start_matches('\u{feff}');
            if let Ok(parsed) = serde_json::from_str::<CustomHeroGridFile>(clean) {
                for cfg in parsed.configs {
                    if !cfg.categories.is_empty() {
                        out.push(cfg);
                    }
                }
            }
        }
    }
    out
}

#[derive(Debug, Clone)]
struct VpkEntry {
    entry_offset: u32,
    entry_length: u32,
    preload: Vec<u8>,
}

fn read_cstr(buf: &[u8], pos: &mut usize) -> Option<String> {
    if *pos >= buf.len() {
        return None;
    }
    let start = *pos;
    while *pos < buf.len() && buf[*pos] != 0 {
        *pos += 1;
    }
    let s = String::from_utf8_lossy(&buf[start..*pos]).to_string();
    if *pos < buf.len() {
        *pos += 1;
    }
    Some(s)
}

fn read_u16_le(buf: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([buf[off], buf[off + 1]])
}

fn read_u32_le(buf: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
}

fn read_i32_le(buf: &[u8], off: usize) -> i32 {
    i32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
}

/// Maps a VPK texture stem like `npc_dota_hero_juggernaut_alt1_png` or
/// `npc_dota_hero_pudge_persona1_png` to `(hero_id, variant_tag)`.
fn resolve_hero_portrait_name(
    vpk_name: &str,
    short_names_desc: &[(String, u32)],
) -> Option<(u32, String)> {
    let rest = vpk_name.strip_prefix("npc_dota_hero_")?;
    let stem = rest
        .strip_suffix("_png")
        .or_else(|| rest.strip_suffix("_psd"))
        .unwrap_or(rest);

    for (short, hero_id) in short_names_desc {
        if stem == short {
            return Some((*hero_id, "base".to_string()));
        }
        if let Some(tail) = stem.strip_prefix(short).and_then(|t| t.strip_prefix('_')) {
            // Accept official Arcana, Persona, Style, and cosmetic portrait variants;
            // skip non-portrait utility masks or coaches.
            let tl = tail.to_lowercase();
            let valid_variant = tl.starts_with("alt")
                || tl.starts_with("persona")
                || tl.starts_with("arcana")
                || tl.starts_with("style")
                || tl.starts_with("carnival")
                || tl == "frostivus";
            if valid_variant {
                let clean_tag: String = tl
                    .chars()
                    .filter(|c| c.is_ascii_alphanumeric() || *c == '_')
                    .collect();
                return Some((*hero_id, clean_tag));
            }
        }
    }
    None
}

/// Ensures VPK top-bar portraits (`vpk_templates/`) and vertical Hero Grid selection portraits
/// (`selection_templates/`) are extracted and up-to-date with the local `pak01_dir.vpk`.
pub fn ensure_vpk_portraits_extracted(
    hero_db: &HeroDb,
    force: bool,
) -> Result<VpkExtractSummary, String> {
    let dota_dir = find_dota_dir().ok_or_else(|| "未检测到本地 Dota 2 安装目录".to_string())?;
    let dir_vpk = dota_dir.join("pak01_dir.vpk");
    let meta = fs::metadata(&dir_vpk).map_err(|e| format!("读取 pak01_dir.vpk 失败: {e}"))?;
    let vpk_len = meta.len();
    let vpk_mtime = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_secs())
        .unwrap_or(0);

    let manifest_path = AppConfig::cache_dir().join("vpk_manifest.json");
    let topbar_dir = AppConfig::vpk_templates_dir();
    let sel_dir = AppConfig::selection_templates_dir();

    if !force {
        if let Ok(text) = fs::read_to_string(&manifest_path) {
            if let Ok(m) = serde_json::from_str::<VpkManifest>(&text) {
                if m.vpk_len == vpk_len
                    && m.vpk_mtime == vpk_mtime
                    && m.topbar_count >= 120
                    && m.selection_count >= 120
                    && count_pngs(&topbar_dir) >= 120
                    && count_pngs(&sel_dir) >= 120
                {
                    return Ok(VpkExtractSummary {
                        dota_dir,
                        topbar_count: m.topbar_count,
                        selection_count: m.selection_count,
                    });
                }
            }
        }
    }

    if hero_db.by_short.is_empty() {
        return Err("英雄元数据为空，暂无法匹配 VPK 头像".to_string());
    }

    // Build longest-first list of (short_name, hero_id) so prefix matching never collides.
    let mut short_names_desc: Vec<(String, u32)> = hero_db
        .by_short
        .iter()
        .map(|(s, &id)| (s.to_lowercase(), id))
        .collect();
    // Add known Valve internal aliases if any differ from OpenDota short_name.
    for (alias, canonical) in [
        ("outworld_destroyer", "obsidian_destroyer"),
        ("underlord", "abyssal_underlord"),
        ("zeus", "zuus"),
        ("io", "wisp"),
        ("wraith_king", "skeleton_king"),
        ("windranger", "windrunner"),
        ("necrophos", "necrolyte"),
        ("shadow_fiend", "nevermore"),
        ("lifestealer", "life_stealer"),
        ("clockwerk", "rattletrap"),
        ("natures_prophet", "furion"),
        ("doom", "doom_bringer"),
        ("magnus", "magnataur"),
        ("timbersaw", "shredder"),
        ("centaur_warrunner", "centaur"),
        ("treant_protector", "treant"),
        ("vengeful_spirit", "vengefulspirit"),
        ("queen_of_pain", "queenofpain"),
    ] {
        if let Some(&id) = hero_db.by_short.get(canonical) {
            if !short_names_desc.iter().any(|(s, _)| s == alias) {
                short_names_desc.push((alias.to_string(), id));
            }
        }
    }
    short_names_desc.sort_by_key(|alias| std::cmp::Reverse(alias.0.len()));

    let dir_bytes = fs::read(&dir_vpk).map_err(|e| format!("读取 pak01_dir.vpk 失败: {e}"))?;
    if dir_bytes.len() < 28 || read_u32_le(&dir_bytes, 0) != 0x55AA_1234 {
        return Err("pak01_dir.vpk 文件头无效".to_string());
    }
    let ver = read_u32_le(&dir_bytes, 4);
    let tree_size = read_u32_le(&dir_bytes, 8) as usize;
    let header_size = if ver == 2 { 28usize } else { 12usize };
    let tree_end = (header_size + tree_size).min(dir_bytes.len());

    let mut pos = header_size;
    let mut grouped: BTreeMap<u16, Vec<(VpkEntry, u32, String, bool)>> = BTreeMap::new();

    while pos < tree_end {
        let Some(ext) = read_cstr(&dir_bytes, &mut pos) else {
            break;
        };
        if ext.is_empty() {
            break;
        }
        while pos < tree_end {
            let Some(path) = read_cstr(&dir_bytes, &mut pos) else {
                break;
            };
            if path.is_empty() {
                break;
            }
            let is_topbar = ext == "vtex_c" && path == "panorama/images/heroes";
            let is_sel = ext == "vtex_c" && path == "panorama/images/heroes/selection";
            while pos < tree_end {
                let Some(name) = read_cstr(&dir_bytes, &mut pos) else {
                    break;
                };
                if name.is_empty() {
                    break;
                }
                if pos + 18 > tree_end {
                    break;
                }
                let preload_bytes = read_u16_le(&dir_bytes, pos + 4) as usize;
                let archive_index = read_u16_le(&dir_bytes, pos + 6);
                let entry_offset = read_u32_le(&dir_bytes, pos + 8);
                let entry_length = read_u32_le(&dir_bytes, pos + 12);
                let pre_start = pos + 18;
                pos = (pre_start + preload_bytes).min(tree_end);

                if (is_topbar || is_sel) && name.starts_with("npc_dota_hero_") {
                    if let Some((hero_id, variant)) =
                        resolve_hero_portrait_name(&name, &short_names_desc)
                    {
                        let preload =
                            if preload_bytes > 0 && pre_start + preload_bytes <= dir_bytes.len() {
                                dir_bytes[pre_start..pre_start + preload_bytes].to_vec()
                            } else {
                                Vec::new()
                            };
                        grouped.entry(archive_index).or_default().push((
                            VpkEntry {
                                entry_offset,
                                entry_length,
                                preload,
                            },
                            hero_id,
                            variant,
                            is_topbar,
                        ));
                    }
                }
            }
        }
    }

    let mut topbar_ok = 0usize;
    let mut sel_ok = 0usize;
    let mut raw_buf = Vec::new();

    for (arch_idx, entries) in grouped {
        let mut arch_file = if arch_idx == 0x7FFF {
            None
        } else {
            let p = dota_dir.join(format!("pak01_{:03}.vpk", arch_idx));
            File::open(&p).ok()
        };

        for (entry, hero_id, variant, is_topbar) in entries {
            let total_len = entry.preload.len() + entry.entry_length as usize;
            if total_len == 0 || total_len > 8 * 1024 * 1024 {
                continue;
            }
            raw_buf.clear();
            raw_buf.extend_from_slice(&entry.preload);
            if entry.entry_length > 0 {
                if arch_idx == 0x7FFF {
                    let off = header_size + tree_size + entry.entry_offset as usize;
                    let end = off + entry.entry_length as usize;
                    if end <= dir_bytes.len() {
                        raw_buf.extend_from_slice(&dir_bytes[off..end]);
                    } else {
                        continue;
                    }
                } else if let Some(ref mut f) = arch_file {
                    if f.seek(SeekFrom::Start(entry.entry_offset as u64)).is_err() {
                        continue;
                    }
                    let old_len = raw_buf.len();
                    raw_buf.resize(old_len + entry.entry_length as usize, 0);
                    if f.read_exact(&mut raw_buf[old_len..]).is_err() {
                        continue;
                    }
                } else {
                    continue;
                }
            }

            let Some(img) = decode_vtex_c(&raw_buf) else {
                continue;
            };
            // Sanity check aspect ratio: skip square icons accidentally placed in heroes/
            if is_topbar && img.width() <= img.height() {
                continue;
            }
            let out_dir = if is_topbar { &topbar_dir } else { &sel_dir };
            let out_path = out_dir.join(format!("{}_{}.png", hero_id, variant));
            if img.save(&out_path).is_ok() {
                if is_topbar {
                    topbar_ok += 1;
                } else {
                    sel_ok += 1;
                }
            }
        }
    }

    let manifest = VpkManifest {
        vpk_path: dir_vpk.to_string_lossy().to_string(),
        vpk_len,
        vpk_mtime,
        topbar_count: topbar_ok,
        selection_count: sel_ok,
    };
    if let Ok(json) = serde_json::to_string_pretty(&manifest) {
        let _ = storage::atomic_write(&manifest_path, json.as_bytes());
    }

    Ok(VpkExtractSummary {
        dota_dir,
        topbar_count: topbar_ok,
        selection_count: sel_ok,
    })
}

fn count_pngs(dir: &Path) -> usize {
    fs::read_dir(dir)
        .map(|it| {
            it.filter_map(|e| e.ok())
                .filter(|e| e.path().extension().and_then(|s| s.to_str()) == Some("png"))
                .count()
        })
        .unwrap_or(0)
}

/// Decodes a Source 2 `.vtex_c` texture (`DXT5`, `DXT1`, `BGRA8888`, `RGBA8888`, or embedded PNG).
pub fn decode_vtex_c(bytes: &[u8]) -> Option<RgbaImage> {
    if bytes.len() < 48 {
        return None;
    }
    let block_offset = read_i32_le(bytes, 8);
    let block_count = read_i32_le(bytes, 12);
    if block_count <= 0 || block_count > 64 {
        return None;
    }
    let table_start = (8i64 + block_offset as i64) as usize;
    let mut data_pos: Option<usize> = None;
    let mut data_size: usize = 0;

    for i in 0..(block_count as usize) {
        let bp = table_start + i * 12;
        if bp + 12 > bytes.len() {
            break;
        }
        if &bytes[bp..bp + 4] == b"DATA" {
            let rel = read_i32_le(bytes, bp + 4);
            let sz = read_u32_le(bytes, bp + 8) as usize;
            let abs = (bp as i64 + 4 + rel as i64) as usize;
            if abs + 32 <= bytes.len() {
                data_pos = Some(abs);
                data_size = sz;
                break;
            }
        }
    }

    let dp = data_pos?;
    let w = read_u16_le(bytes, dp + 20) as u32;
    let h = read_u16_le(bytes, dp + 22) as u32;
    let fmt = bytes[dp + 26];
    let pixel_start = dp + data_size;
    if w == 0 || h == 0 || w > 2048 || h > 2048 || pixel_start >= bytes.len() {
        return None;
    }

    // Formats 16 (PNG_RGBA8888) and 18 (PNG_DXT5) store a standard PNG stream directly.
    if fmt == 16 || fmt == 18 || bytes[pixel_start..].starts_with(&[0x89, 0x50, 0x4E, 0x47]) {
        let slice = if bytes[pixel_start..].starts_with(&[0x89, 0x50, 0x4E, 0x47]) {
            &bytes[pixel_start..]
        } else if let Some(rel) = bytes[dp..]
            .windows(4)
            .position(|w| w == [0x89, 0x50, 0x4E, 0x47])
        {
            &bytes[dp + rel..]
        } else {
            return None;
        };
        return image::load_from_memory(slice).ok().map(|im| im.to_rgba8());
    }

    // Format 28 = BGRA8888, Format 4 = RGBA8888.
    // Source 2 stores mipmaps smallest-to-largest, so full mip 0 sits at the tail of the buffer.
    if fmt == 28 || fmt == 4 {
        let need = (w * h * 4) as usize;
        if bytes.len() < pixel_start + need {
            return None;
        }
        let pix = &bytes[bytes.len() - need..];
        let mut out = RgbaImage::new(w, h);
        for y in 0..h {
            for x in 0..w {
                let idx = ((y * w + x) * 4) as usize;
                let px = if fmt == 28 {
                    // BGRA -> RGBA
                    Rgba([pix[idx + 2], pix[idx + 1], pix[idx], pix[idx + 3]])
                } else {
                    Rgba([pix[idx], pix[idx + 1], pix[idx + 2], pix[idx + 3]])
                };
                out.put_pixel(x, y, px);
            }
        }
        return Some(out);
    }

    // Format 2 = DXT5 (BC3): 16 bytes per 4x4 block.
    // Source 2 Panorama portraits commonly encode DXT5 in Scaled YCoCg (marked in REDI metadata).
    if fmt == 2 {
        let bw = w.div_ceil(4);
        let bh = h.div_ceil(4);
        let need = (bw * bh * 16) as usize;
        if bytes.len() < pixel_start + need {
            return None;
        }
        let is_ycocg = bytes[..pixel_start]
            .windows(5)
            .any(|win| win.eq_ignore_ascii_case(b"YCoCg"));
        let pix = &bytes[bytes.len() - need..];
        return Some(decode_dxt5(pix, w, h, is_ycocg));
    }

    // Format 1 = DXT1 (BC1): 8 bytes per 4x4 block.
    if fmt == 1 {
        let bw = w.div_ceil(4);
        let bh = h.div_ceil(4);
        let need = (bw * bh * 8) as usize;
        if bytes.len() < pixel_start + need {
            return None;
        }
        let pix = &bytes[bytes.len() - need..];
        return Some(decode_dxt1(pix, w, h));
    }

    None
}

#[inline]
fn rgb565_to_rgb888(c: u16) -> [u8; 3] {
    let r5 = ((c >> 11) & 0x1F) as u8;
    let g6 = ((c >> 5) & 0x3F) as u8;
    let b5 = (c & 0x1F) as u8;
    [
        (r5 << 3) | (r5 >> 2),
        (g6 << 2) | (g6 >> 4),
        (b5 << 3) | (b5 >> 2),
    ]
}

fn decode_dxt5(src: &[u8], w: u32, h: u32, is_ycocg: bool) -> RgbaImage {
    let mut out = RgbaImage::new(w, h);
    let bw = w.div_ceil(4);
    let bh = h.div_ceil(4);

    for by in 0..bh {
        for bx in 0..bw {
            let off = ((by * bw + bx) * 16) as usize;
            let blk = &src[off..off + 16];

            // Alpha palette (BC3)
            let a0 = blk[0];
            let a1 = blk[1];
            let mut apal = [0u8; 8];
            apal[0] = a0;
            apal[1] = a1;
            if a0 > a1 {
                for k in 1..=6 {
                    apal[k + 1] =
                        (((7 - k) as u16 * a0 as u16 + k as u16 * a1 as u16 + 3) / 7) as u8;
                }
            } else {
                for k in 1..=4 {
                    apal[k + 1] =
                        (((5 - k) as u16 * a0 as u16 + k as u16 * a1 as u16 + 2) / 5) as u8;
                }
                apal[6] = 0;
                apal[7] = 255;
            }
            let mut abits: u64 = 0;
            for i in 0..6 {
                abits |= (blk[2 + i] as u64) << (8 * i);
            }

            // Color palette (always 4-color interpolation in BC3)
            let c0 = u16::from_le_bytes([blk[8], blk[9]]);
            let c1 = u16::from_le_bytes([blk[10], blk[11]]);
            let rgb0 = rgb565_to_rgb888(c0);
            let rgb1 = rgb565_to_rgb888(c1);
            let mut cpal = [[0u8; 3]; 4];
            cpal[0] = rgb0;
            cpal[1] = rgb1;
            for ch in 0..3 {
                cpal[2][ch] = ((2 * rgb0[ch] as u16 + rgb1[ch] as u16 + 1) / 3) as u8;
                cpal[3][ch] = ((rgb0[ch] as u16 + 2 * rgb1[ch] as u16 + 1) / 3) as u8;
            }
            let cbits = u32::from_le_bytes([blk[12], blk[13], blk[14], blk[15]]);

            for py in 0..4u32 {
                let y = by * 4 + py;
                if y >= h {
                    continue;
                }
                for px in 0..4u32 {
                    let x = bx * 4 + px;
                    if x >= w {
                        continue;
                    }
                    let idx = (py * 4 + px) as usize;
                    let a = apal[((abits >> (3 * idx)) & 7) as usize];
                    let c = cpal[((cbits >> (2 * idx)) & 3) as usize];
                    let px_out = if is_ycocg {
                        // Valve Source 2 Scaled YCoCg DXT5: R=Co, G=Cg, B=scale, A=Y
                        let s = ((c[2] >> 3) as f32) + 1.0;
                        let co = (c[0] as f32 - 128.0) / s;
                        let cg = (c[1] as f32 - 128.0) / s;
                        let luma = a as f32;
                        let rr = (luma + co - cg).round().clamp(0.0, 255.0) as u8;
                        let gg = (luma + cg).round().clamp(0.0, 255.0) as u8;
                        let bb = (luma - co - cg).round().clamp(0.0, 255.0) as u8;
                        Rgba([rr, gg, bb, 255])
                    } else {
                        Rgba([c[0], c[1], c[2], a])
                    };
                    out.put_pixel(x, y, px_out);
                }
            }
        }
    }
    out
}

fn decode_dxt1(src: &[u8], w: u32, h: u32) -> RgbaImage {
    let mut out = RgbaImage::new(w, h);
    let bw = w.div_ceil(4);
    let bh = h.div_ceil(4);

    for by in 0..bh {
        for bx in 0..bw {
            let off = ((by * bw + bx) * 8) as usize;
            let blk = &src[off..off + 8];
            let c0 = u16::from_le_bytes([blk[0], blk[1]]);
            let c1 = u16::from_le_bytes([blk[2], blk[3]]);
            let rgb0 = rgb565_to_rgb888(c0);
            let rgb1 = rgb565_to_rgb888(c1);
            let mut cpal = [[0u8; 4]; 4];
            cpal[0] = [rgb0[0], rgb0[1], rgb0[2], 255];
            cpal[1] = [rgb1[0], rgb1[1], rgb1[2], 255];
            if c0 > c1 {
                for ch in 0..3 {
                    cpal[2][ch] = ((2 * rgb0[ch] as u16 + rgb1[ch] as u16 + 1) / 3) as u8;
                    cpal[3][ch] = ((rgb0[ch] as u16 + 2 * rgb1[ch] as u16 + 1) / 3) as u8;
                }
                cpal[2][3] = 255;
                cpal[3][3] = 255;
            } else {
                for ch in 0..3 {
                    cpal[2][ch] = ((rgb0[ch] as u16 + rgb1[ch] as u16) / 2) as u8;
                }
                cpal[2][3] = 255;
                cpal[3] = [0, 0, 0, 0];
            }
            let cbits = u32::from_le_bytes([blk[4], blk[5], blk[6], blk[7]]);
            for py in 0..4u32 {
                let y = by * 4 + py;
                if y >= h {
                    continue;
                }
                for px in 0..4u32 {
                    let x = bx * 4 + px;
                    if x >= w {
                        continue;
                    }
                    let idx = (py * 4 + px) as usize;
                    let c = cpal[((cbits >> (2 * idx)) & 3) as usize];
                    out.put_pixel(x, y, Rgba(c));
                }
            }
        }
    }
    out
}

/// Returns total unique VPK + Steam + Custom portrait files for status display.
pub fn vpk_topbar_count() -> usize {
    count_pngs(&AppConfig::vpk_templates_dir())
}

#[allow(dead_code)]
pub fn vpk_selection_count() -> usize {
    count_pngs(&AppConfig::selection_templates_dir())
}

/// Builds a map `hero_id -> Vec<PathBuf>` for all extracted vertical selection portraits.
pub fn load_selection_template_paths() -> HashMap<u32, Vec<PathBuf>> {
    let mut map: HashMap<u32, Vec<PathBuf>> = HashMap::new();
    let dir = AppConfig::selection_templates_dir();
    let Ok(entries) = fs::read_dir(dir) else {
        return map;
    };
    for ent in entries.flatten() {
        let p = ent.path();
        if p.extension().and_then(|s| s.to_str()) != Some("png") {
            continue;
        }
        let Some(stem) = p.file_stem().and_then(|s| s.to_str()) else {
            continue;
        };
        let Some(id_str) = stem.split('_').next() else {
            continue;
        };
        if let Ok(hero_id) = id_str.parse::<u32>() {
            map.entry(hero_id).or_default().push(p);
        }
    }
    // Prefer `_base.png` first for each hero
    for list in map.values_mut() {
        list.sort_by_key(|p| {
            let is_base = p
                .file_stem()
                .and_then(|s| s.to_str())
                .map(|s| s.ends_with("_base"))
                .unwrap_or(false);
            if is_base {
                0
            } else {
                1
            }
        });
    }
    map
}
