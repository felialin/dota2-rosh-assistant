use crate::config::Position;
use image::imageops::{resize, FilterType};
use image::{Rgba, RgbaImage};
use windows::core::HSTRING;
use windows::Globalization::Language;
use windows::Graphics::Imaging::{BitmapPixelFormat, SoftwareBitmap};
use windows::Media::Ocr::OcrEngine;
use windows::Storage::Streams::DataWriter;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DraftPhase {
    NotDraft,
    Picking,
    Strategy,
}

pub struct RoleOcr {
    engine: Option<OcrEngine>,
    fallback_en: Option<OcrEngine>,
    pub lang_tag: String,
}

fn try_create_ocr_engine(tag: &str) -> Option<OcrEngine> {
    let lang = Language::CreateLanguage(&HSTRING::from(tag)).ok()?;
    if !OcrEngine::IsLanguageSupported(&lang).unwrap_or(false) {
        return None;
    }
    OcrEngine::TryCreateFromLanguage(&lang).ok()
}

impl RoleOcr {
    pub fn new() -> Self {
        let mut primary: Option<(OcrEngine, String)> = None;
        for tag in ["zh-Hans-CN", "zh-Hans", "zh-CN"] {
            if let Some(eng) = try_create_ocr_engine(tag) {
                primary = Some((eng, tag.to_string()));
                break;
            }
        }
        let en_engine = try_create_ocr_engine("en-US").or_else(|| try_create_ocr_engine("en-GB"));

        if let Some((eng, tag)) = primary {
            let combined_tag = if en_engine.is_some() {
                format!("{tag}+en-US")
            } else {
                tag
            };
            return Self {
                engine: Some(eng),
                fallback_en: en_engine,
                lang_tag: combined_tag,
            };
        }
        if let Some(eng) = en_engine {
            return Self {
                engine: Some(eng),
                fallback_en: None,
                lang_tag: "en-US".to_string(),
            };
        }
        if let Ok(engine) = OcrEngine::TryCreateFromUserProfileLanguages() {
            let tag = engine
                .RecognizerLanguage()
                .and_then(|l| l.LanguageTag())
                .map(|s| s.to_string())
                .unwrap_or_else(|_| "system".to_string());
            return Self {
                engine: Some(engine),
                fallback_en: None,
                lang_tag: tag,
            };
        }
        Self {
            engine: None,
            fallback_en: None,
            lang_tag: "none".to_string(),
        }
    }

    /// Reads the center draft timer/status banner (`x: 0.43..0.57, y: 0.00..0.11`)
    /// to verify whether Dota 2 is actually on the Hero Selection / Strategy screen.
    pub fn read_draft_phase(&self, center_crop: &RgbaImage) -> (DraftPhase, String) {
        let Some(engine) = &self.engine else {
            return (DraftPhase::NotDraft, String::new());
        };
        let prep_inv = preprocess_for_ocr(center_crop, true);
        let text = run_engine_on_rgba(engine, &prep_inv).unwrap_or_default();
        let phase = classify_draft_phase(&text);
        if phase != DraftPhase::NotDraft {
            return (phase, text);
        }
        let prep_norm = preprocess_for_ocr(center_crop, false);
        let text2 = run_engine_on_rgba(engine, &prep_norm).unwrap_or_default();
        let phase2 = classify_draft_phase(&text2);
        if phase2 != DraftPhase::NotDraft {
            return (phase2, text2);
        }
        if let Some(en) = &self.fallback_en {
            for prep in [&prep_inv, &prep_norm] {
                if let Ok(t_en) = run_engine_on_rgba(en, prep) {
                    let ph_en = classify_draft_phase(&t_en);
                    if ph_en != DraftPhase::NotDraft {
                        return (ph_en, t_en);
                    }
                }
            }
        }
        (DraftPhase::NotDraft, text)
    }

    /// Reads the left-side Strategy Time banner ("使用英雄 · 殁境神蚀者" or "PLAYING AS ...")
    /// and matches the official Chinese or English hero name (longest match first).
    pub fn read_self_hero(
        &self,
        left_crop: &RgbaImage,
        hero_names: &[(u32, String)],
    ) -> (Option<u32>, String) {
        let Some(engine) = &self.engine else {
            return (None, String::new());
        };
        let prep_inv = preprocess_for_ocr(left_crop, true);
        let text = run_engine_on_rgba(engine, &prep_inv).unwrap_or_default();
        if let Some(hid) = match_hero_name_in_text(&text, hero_names) {
            return (Some(hid), text);
        }
        let prep_norm = preprocess_for_ocr(left_crop, false);
        let text2 = run_engine_on_rgba(engine, &prep_norm).unwrap_or_default();
        if let Some(hid) = match_hero_name_in_text(&text2, hero_names) {
            return (Some(hid), text2);
        }
        if let Some(en) = &self.fallback_en {
            for prep in [&prep_inv, &prep_norm] {
                if let Ok(t_en) = run_engine_on_rgba(en, prep) {
                    if let Some(hid) = match_hero_name_in_text(&t_en, hero_names) {
                        return (Some(hid), t_en);
                    }
                }
            }
        }
        (None, text)
    }

    /// Reads a small free-form text crop, such as the player name above a draft portrait.
    /// Both polarity variants (and English fallback when Latin text is expected) are tried.
    pub fn read_text_variants(&self, crop: &RgbaImage) -> Vec<String> {
        let Some(engine) = &self.engine else {
            return Vec::new();
        };
        let prep_inv = preprocess_for_ocr(crop, true);
        let prep_norm = preprocess_for_ocr(crop, false);
        let mut out = vec![
            run_engine_on_rgba(engine, &prep_inv).unwrap_or_default(),
            run_engine_on_rgba(engine, &prep_norm).unwrap_or_default(),
        ];
        if let Some(en) = &self.fallback_en {
            if let Ok(t) = run_engine_on_rgba(en, &prep_inv) {
                if !t.trim().is_empty() && !out.contains(&t) {
                    out.push(t);
                }
            }
            if let Ok(t) = run_engine_on_rgba(en, &prep_norm) {
                if !t.trim().is_empty() && !out.contains(&t) {
                    out.push(t);
                }
            }
        }
        out
    }

    pub fn read_role(&self, crop: &RgbaImage) -> (Option<Position>, String) {
        let Some(engine) = &self.engine else {
            return (None, String::new());
        };

        // Pass 1: inverted high-contrast black-text-on-white (best for Dota 2 white UI text)
        let prep_inv = preprocess_for_ocr(crop, true);
        let mut first_text = String::new();
        if let Ok(text) = run_engine_on_rgba(engine, &prep_inv) {
            if let Some(pos) = classify_role_text(&text) {
                return (Some(pos), text);
            }
            if !text.trim().is_empty() {
                first_text = text;
            }
        }

        // Pass 2: normal polarity
        let prep_norm = preprocess_for_ocr(crop, false);
        if let Ok(text) = run_engine_on_rgba(engine, &prep_norm) {
            if let Some(pos) = classify_role_text(&text) {
                return (Some(pos), text);
            }
            if first_text.is_empty() && !text.trim().is_empty() {
                first_text = text;
            }
        }

        // Pass 3: dedicated English OCR engine fallback (essential when Dota 2 UI is English
        // on a Chinese Windows host whose zh-Hans-CN recognizer mangles Latin uppercase glyphs)
        if let Some(en) = &self.fallback_en {
            for prep in [&prep_inv, &prep_norm] {
                if let Ok(t_en) = run_engine_on_rgba(en, prep) {
                    if let Some(pos) = classify_role_text(&t_en) {
                        return (Some(pos), t_en);
                    }
                    if first_text.is_empty() && !t_en.trim().is_empty() {
                        first_text = t_en;
                    }
                }
            }
        }

        (None, first_text)
    }

    /// Reads all 5 role label regions for one team and applies uniqueness propagation.
    /// Returns (resolved_roles, raw_hit_count).
    pub fn read_team_roles(
        &self,
        crops: &[RgbaImage; 5],
    ) -> ([Option<Position>; 5], usize, [String; 5]) {
        let mut raw_roles = [None; 5];
        let mut raw_texts: [String; 5] = Default::default();
        let mut hit_count = 0usize;
        for i in 0..5 {
            let (role, text) = self.read_role(&crops[i]);
            if role.is_some() {
                hit_count += 1;
            }
            raw_roles[i] = role;
            raw_texts[i] = text;
        }
        let resolved = resolve_team_roles(&raw_roles);
        (resolved, hit_count, raw_texts)
    }
}

fn preprocess_for_ocr(crop: &RgbaImage, invert: bool) -> RgbaImage {
    let scale = if crop.height() < 28 {
        4
    } else if crop.height() < 48 {
        3
    } else {
        2
    };
    let up = resize(
        crop,
        (crop.width() * scale).max(64),
        (crop.height() * scale).max(32),
        FilterType::CatmullRom,
    );
    let pad = 10u32;
    let bg = if invert {
        Rgba([255, 255, 255, 255])
    } else {
        Rgba([0, 0, 0, 255])
    };
    let mut out = RgbaImage::from_pixel(up.width() + pad * 2, up.height() + pad * 2, bg);

    for (x, y, p) in up.enumerate_pixels() {
        let l = 0.299 * p[0] as f32 + 0.587 * p[1] as f32 + 0.114 * p[2] as f32;
        // Stretch contrast around bright Dota 2 UI text
        let stretched = ((l - 70.0) * 1.9).clamp(0.0, 255.0);
        let v = if invert {
            (255.0 - stretched) as u8
        } else {
            stretched as u8
        };
        out.put_pixel(x + pad, y + pad, Rgba([v, v, v, 255]));
    }
    out
}

fn run_engine_on_rgba(engine: &OcrEngine, img: &RgbaImage) -> Result<String, String> {
    let w = img.width() as i32;
    let h = img.height() as i32;
    let mut bgra = Vec::with_capacity((w * h * 4) as usize);
    for p in img.pixels() {
        bgra.push(p[2]);
        bgra.push(p[1]);
        bgra.push(p[0]);
        bgra.push(255);
    }

    let writer = DataWriter::new().map_err(|e| e.to_string())?;
    writer.WriteBytes(&bgra).map_err(|e| e.to_string())?;
    let ibuf = writer.DetachBuffer().map_err(|e| e.to_string())?;

    let bitmap = SoftwareBitmap::CreateCopyWithAlphaFromBuffer(
        &ibuf,
        BitmapPixelFormat::Bgra8,
        w,
        h,
        windows::Graphics::Imaging::BitmapAlphaMode::Ignore,
    )
    .map_err(|e| e.to_string())?;

    let op = engine.RecognizeAsync(&bitmap).map_err(|e| e.to_string())?;
    let res = op.get().map_err(|e| e.to_string())?;
    let text = res.Text().map_err(|e| e.to_string())?.to_string();
    Ok(text)
}

fn normalize_zh_variant(c: char) -> char {
    match c {
        '獸' => '兽',
        '嵐' => '岚',
        '發' => '发',
        '衛' => '卫',
        '靈' => '灵',
        '龍' => '龙',
        '鳳' => '凤',
        '鳥' => '鸟',
        '聖' => '圣',
        '劍' => '剑',
        '雙' => '双',
        '頭' => '头',
        '戰' => '战',
        '術' => '术',
        '師' => '师',
        '獵' => '猎',
        '騎' => '骑',
        '鐵' => '铁',
        '鋼' => '钢',
        '風' => '风',
        '雲' => '云',
        '電' => '电',
        '滅' => '灭',
        '護' => '护',
        '軍' => '军',
        '團' => '团',
        '馬' => '马',
        '魚' => '鱼',
        '蟲' => '虫',
        '齊' => '齐',
        '敵' => '敌',
        '隱' => '隐',
        '刺' => '刺',
        '燼' => '烬',
        '貓' => '猫',
        '熊' => '熊',
        other => other,
    }
}

/// Finds the longest official Chinese or English hero name contained inside OCR text.
pub fn match_hero_name_in_text(raw: &str, hero_names: &[(u32, String)]) -> Option<u32> {
    let compact: String = raw
        .chars()
        .filter(|c| !c.is_whitespace() && !c.is_ascii_punctuation() && *c != '·' && *c != '．')
        .map(normalize_zh_variant)
        .flat_map(|c| c.to_lowercase())
        .collect();
    if compact.is_empty() {
        return None;
    }
    let mut candidates: Vec<&(u32, String)> = hero_names
        .iter()
        .filter(|(_, nm)| nm.chars().count() >= 1)
        .collect();
    // Longest hero name first so multi-char names win over short names like "兽" / "Io".
    candidates.sort_by_key(|candidate| std::cmp::Reverse(candidate.1.chars().count()));
    for (id, nm) in candidates {
        let clean: String = nm
            .chars()
            .filter(|c| !c.is_whitespace() && !c.is_ascii_punctuation() && *c != '·' && *c != '．')
            .map(normalize_zh_variant)
            .flat_map(|c| c.to_lowercase())
            .collect();
        if clean.is_empty() {
            continue;
        }
        // Guard tiny 2-letter ASCII hero names ("io") from matching inside arbitrary English words
        if clean.is_ascii() && clean.len() < 3 {
            let word_hit = raw
                .split(|c: char| !c.is_ascii_alphanumeric())
                .any(|w| !w.is_empty() && w.eq_ignore_ascii_case(&clean));
            if word_hit {
                return Some(*id);
            }
            continue;
        }
        if compact.contains(&clean) {
            return Some(*id);
        }
    }
    None
}

/// Classifies Dota 2's center top-bar draft banner text into NotDraft / Picking / Strategy.
pub fn classify_draft_phase(raw: &str) -> DraftPhase {
    let compact: String = raw.chars().filter(|c| !c.is_whitespace()).collect();
    let lower = compact.to_lowercase();
    if compact.contains("决策")
        || compact.contains("战略")
        || lower.contains("strategy")
        || lower.contains("стратег")
    {
        return DraftPhase::Strategy;
    }
    if compact.contains("选人")
        || compact.contains("禁用")
        || compact.contains("全英雄")
        || compact.contains("轮到")
        || compact.contains("选择")
        || compact.contains("阶段")
        || compact.contains("队长")
        || compact.contains("备用")
        || compact.contains("剩余")
        || compact.contains("正在")
        || compact.contains("准备")
        || compact.contains("最后")
        || lower.contains("allpick")
        || lower.contains("pickyourhero")
        || lower.contains("radiantpick")
        || lower.contains("direpick")
        || lower.contains("radiantban")
        || lower.contains("direban")
        || lower.contains("picking")
        || lower.contains("banning")
        || lower.contains("draft")
        || lower.contains("captain")
        || lower.contains("reserve")
        || lower.contains("remaining")
        || lower.contains("bonus")
        || lower.contains("выбор")
        || lower.contains("запрет")
    {
        return DraftPhase::Picking;
    }
    DraftPhase::NotDraft
}

/// Classifies Chinese, English, and Russian Dota 2 Ranked Role text.
pub fn classify_role_text(raw: &str) -> Option<Position> {
    let compact: String = raw
        .chars()
        .filter(|c| !c.is_whitespace() && !c.is_ascii_punctuation())
        .collect();
    if compact.is_empty() {
        return None;
    }
    let lower = compact.to_lowercase();

    // Chinese checks — check "纯辅助" BEFORE "辅助"!
    if compact.contains("纯辅助") || compact.contains("纯辅") || compact.contains("硬辅") {
        return Some(Position::HardSupport);
    }
    if compact.contains("优势路") || compact.contains("优势") {
        return Some(Position::Safe);
    }
    if compact.contains("劣势路") || compact.contains("劣势") {
        return Some(Position::Off);
    }
    if compact.contains("中路") || compact.contains("中单") {
        return Some(Position::Mid);
    }
    if compact.contains("半辅助") || compact.contains("软辅") || compact.contains("辅助") {
        return Some(Position::SoftSupport);
    }

    // English checks (tolerant of common WinRT uppercase OCR slips such as SATE/SUPP)
    if lower.contains("hardsupport") || lower.contains("hardsupp") || lower.contains("hard") {
        return Some(Position::HardSupport);
    }
    if lower.contains("softsupport")
        || lower.contains("softsupp")
        || lower.contains("soft")
        || lower.contains("support")
    {
        return Some(Position::SoftSupport);
    }
    if lower.contains("safelane")
        || lower.contains("satelane")
        || lower.contains("safe")
        || lower.contains("carry")
    {
        return Some(Position::Safe);
    }
    if lower.contains("midlane") || lower.contains("middle") || lower.contains("mid") {
        return Some(Position::Mid);
    }
    if lower.contains("offlane") || lower.contains("off") {
        return Some(Position::Off);
    }

    // Russian Ranked Roles checks
    if lower.contains("полнаяподдержка") {
        return Some(Position::HardSupport);
    }
    if lower.contains("поддержка") {
        return Some(Position::SoftSupport);
    }
    if lower.contains("легкая") || lower.contains("лёгкая") {
        return Some(Position::Safe);
    }
    if lower.contains("центр") || lower.contains("мид") {
        return Some(Position::Mid);
    }
    if lower.contains("сложная") {
        return Some(Position::Off);
    }

    None
}

/// Deduplicates duplicate OCR hits and deduces the 5th missing role when 4 distinct roles match.
pub fn resolve_team_roles(raw: &[Option<Position>; 5]) -> [Option<Position>; 5] {
    let mut out = [None; 5];
    let mut used = [false; 5];
    for i in 0..5 {
        if let Some(p) = raw[i] {
            if !used[p.index()] {
                used[p.index()] = true;
                out[i] = Some(p);
            }
        }
    }
    let remaining_slots: Vec<usize> = (0..5).filter(|&i| out[i].is_none()).collect();
    let remaining_roles: Vec<Position> = Position::ALL
        .iter()
        .copied()
        .filter(|p| !used[p.index()])
        .collect();
    if remaining_slots.len() == 1 && remaining_roles.len() == 1 {
        out[remaining_slots[0]] = Some(remaining_roles[0]);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classifies_zh_and_en_roles_correctly() {
        assert_eq!(classify_role_text("纯辅助"), Some(Position::HardSupport));
        assert_eq!(classify_role_text("纯 辅 助"), Some(Position::HardSupport));
        assert_eq!(classify_role_text("辅助"), Some(Position::SoftSupport));
        assert_eq!(classify_role_text("优势路"), Some(Position::Safe));
        assert_eq!(classify_role_text("中路"), Some(Position::Mid));
        assert_eq!(classify_role_text("劣势路"), Some(Position::Off));
        assert_eq!(
            classify_role_text("Hard Support"),
            Some(Position::HardSupport)
        );
        assert_eq!(
            classify_role_text("Soft Support"),
            Some(Position::SoftSupport)
        );
        assert_eq!(classify_role_text("Mid Lane"), Some(Position::Mid));
        assert_eq!(classify_role_text("中"), None);
        assert_eq!(classify_role_text("辅"), None);
        assert_eq!(classify_role_text("优"), None);
    }

    #[test]
    fn deduces_fifth_missing_role() {
        let raw = [
            Some(Position::Mid),
            Some(Position::Safe),
            None,
            Some(Position::SoftSupport),
            Some(Position::HardSupport),
        ];
        let resolved = resolve_team_roles(&raw);
        assert_eq!(resolved[2], Some(Position::Off));
    }

    #[test]
    fn matches_self_hero_name_in_banner_ocr() {
        let heroes = vec![
            (76, "殁境神蚀者".to_string()),
            (76, "Outworld Destroyer".to_string()),
            (51, "发条技师".to_string()),
            (91, "Io".to_string()),
            (137, "獸".to_string()),
            (1, "敌法师".to_string()),
            (1, "Anti-Mage".to_string()),
        ];
        assert_eq!(
            match_hero_name_in_text("、 5 0 ， 0 0 使 用 英 雄 ． 殁 境 神 蚀 者", &heroes),
            Some(76)
        );
        assert_eq!(
            match_hero_name_in_text("使 用 英 雄 ． 发 条 技 师", &heroes),
            Some(51)
        );
        assert_eq!(
            match_hero_name_in_text("PLAYING AS OUTWORLD DESTROYER", &heroes),
            Some(76)
        );
        assert_eq!(
            match_hero_name_in_text("PLAYING AS ANTI-MAGE", &heroes),
            Some(1)
        );
        assert_eq!(match_hero_name_in_text("HERO SELECTION", &heroes), None);
        assert_eq!(match_hero_name_in_text("PLAYING AS IO", &heroes), Some(91));
        assert_eq!(classify_draft_phase("PICK YOUR HERO"), DraftPhase::Picking);
        assert_eq!(classify_draft_phase("STRATEGY TIME"), DraftPhase::Strategy);
        assert_eq!(
            classify_role_text("Полная поддержка"),
            Some(Position::HardSupport)
        );
    }
}
