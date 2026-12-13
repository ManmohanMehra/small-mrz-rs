//! Deterministic ICAO 9303 MRZ parser, traceable OCR repair, and validator (TD1, TD2, TD3).

use serde::Serialize;
use std::collections::BTreeMap;

#[derive(Debug, Clone, Serialize)]
pub struct MrzFields {
    pub document_type: String,
    pub issuing_country: String,
    pub surname: String,
    pub given_names: String,
    pub document_number: String,
    pub nationality: String,
    pub birth_date: String,
    pub sex: String,
    pub expiry_date: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct CorrectionRecord {
    pub line_index: usize,
    pub char_index: usize,
    pub field: String,
    pub raw_char: String,
    pub corrected_char: String,
    pub reason: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct ParseResult {
    pub valid: bool,
    pub mrz_format: String,
    pub corrected_lines: Vec<String>,
    pub corrections: Vec<CorrectionRecord>,
    pub checksums: BTreeMap<String, bool>,
    pub errors: Vec<String>,
    pub fields: Option<MrzFields>,
}

fn char_value(c: char) -> Option<u32> {
    match c {
        '<' => Some(0),
        '0'..='9' => Some(c as u32 - '0' as u32),
        'A'..='Z' => Some(c as u32 - 'A' as u32 + 10),
        _ => None,
    }
}

pub fn compute_check_digit(s: &str) -> Option<char> {
    const WEIGHTS: [u32; 3] = [7, 3, 1];
    let mut total = 0u32;
    for (i, ch) in s.chars().enumerate() {
        total += char_value(ch)? * WEIGHTS[i % 3];
    }
    char::from_digit(total % 10, 10)
}

fn verify_check(field: &str, check: char, allow_empty_filler: bool) -> bool {
    if allow_empty_filler && field.chars().all(|c| c == '<') && (check == '<' || check == '0') {
        return true;
    }
    compute_check_digit(field) == Some(check)
}

fn clean_name(raw: &str) -> (String, String) {
    let mut parts = raw.splitn(2, "<<");
    let surname = parts.next().unwrap_or("").replace('<', " ").trim().to_string();
    let given = parts
        .next()
        .unwrap_or("")
        .replace('<', " ")
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    (surname, given)
}

fn fmt_yymmdd(raw: &str, is_expiry: bool) -> String {
    if raw.len() != 6 || !raw.chars().all(|c| c.is_ascii_digit()) {
        return raw.to_string();
    }
    let yy: u32 = raw[0..2].parse().unwrap_or(0);
    let year = if is_expiry || yy <= 26 { 2000 + yy } else { 1900 + yy };
    format!("{year:04}-{}-{}", &raw[2..4], &raw[4..6])
}

/// Align ±8-char CTC length drift strictly via `<` fillers (never inventing alphanumerics).
fn align_filler_lengths(raw_lines: &[String]) -> (Vec<String>, Vec<CorrectionRecord>) {
    let candidates: &[usize] = match raw_lines.len() {
        3 => &[30],
        2 => &[44, 36],
        _ => return (raw_lines.to_vec(), vec![]),
    };
    let mean = raw_lines.iter().map(|l| l.len()).sum::<usize>() as f32 / raw_lines.len() as f32;
    let target = *candidates
        .iter()
        .min_by(|&&a, &&b| (mean - a as f32).abs().total_cmp(&(mean - b as f32).abs()))
        .unwrap();
    if raw_lines.iter().any(|l| l.len().abs_diff(target) > 8) {
        return (raw_lines.to_vec(), vec![]);
    }

    let mut out = Vec::with_capacity(raw_lines.len());
    let mut fixes = Vec::new();
    for (li, ln) in raw_lines.iter().enumerate() {
        let len = ln.len();
        if len == target {
            out.push(ln.clone());
        } else if len < target && ln.ends_with('<') {
            let diff = target - len;
            for k in 0..diff {
                fixes.push(CorrectionRecord {
                    line_index: li,
                    char_index: len + k,
                    field: "line_length".into(),
                    raw_char: String::new(),
                    corrected_char: "<".into(),
                    reason: "trailing_filler_padding".into(),
                });
            }
            out.push(format!("{ln}{}", "<".repeat(diff)));
        } else if len > target && ln.ends_with(&"<".repeat(len - target)) {
            let diff = len - target;
            for k in 0..diff {
                fixes.push(CorrectionRecord {
                    line_index: li,
                    char_index: target + k,
                    field: "line_length".into(),
                    raw_char: "<".into(),
                    corrected_char: String::new(),
                    reason: "trailing_filler_trim".into(),
                });
            }
            out.push(ln[..target].to_string());
        } else {
            return (raw_lines.to_vec(), vec![]);
        }
    }
    (out, fixes)
}

/// Apply typed OCR corrections in strictly numeric positions (e.g. O->0, I->1, B->8, S->5, Z->2).
fn repair_numeric_span(
    lines: &mut [String],
    li: usize,
    start: usize,
    end: usize,
    field: &str,
    fixes: &mut Vec<CorrectionRecord>,
) {
    let bytes = unsafe { lines[li].as_bytes_mut() };
    for idx in start..end {
        let orig = bytes[idx] as char;
        let repl = match orig {
            'O' | 'D' | 'Q' => Some('0'),
            'I' | 'L' => Some('1'),
            'Z' => Some('2'),
            'S' => Some('5'),
            'G' => Some('6'),
            'B' => Some('8'),
            _ => None,
        };
        if let Some(ch) = repl {
            bytes[idx] = ch as u8;
            fixes.push(CorrectionRecord {
                line_index: li,
                char_index: idx,
                field: field.into(),
                raw_char: orig.to_string(),
                corrected_char: ch.to_string(),
                reason: "typed_numeric_ocr_repair".into(),
            });
        }
    }
}

pub fn parse_mrz(raw_lines: &[String]) -> ParseResult {
    let (mut lines, mut fixes) = align_filler_lengths(raw_lines);
    let mut checksums = BTreeMap::new();
    let mut errors = Vec::new();

    // TD3 (Passports: 2 x 44)
    if lines.len() == 2 && lines[0].len() == 44 && lines[1].len() == 44 {
        repair_numeric_span(&mut lines, 1, 9, 10, "document_number_check", &mut fixes);
        repair_numeric_span(&mut lines, 1, 13, 20, "birth_date", &mut fixes);
        repair_numeric_span(&mut lines, 1, 21, 28, "expiry_date", &mut fixes);
        repair_numeric_span(&mut lines, 1, 43, 44, "composite_check", &mut fixes);

        let (l1, l2) = (&lines[0], &lines[1]);
        let doc_no = &l2[0..9];
        let doc_cd = l2.as_bytes()[9] as char;
        let nat = &l2[10..13];
        let dob = &l2[13..19];
        let dob_cd = l2.as_bytes()[19] as char;
        let sex = &l2[20..21];
        let exp = &l2[21..27];
        let exp_cd = l2.as_bytes()[27] as char;
        let opt = &l2[28..42];
        let opt_cd = l2.as_bytes()[42] as char;
        let comp_cd = l2.as_bytes()[43] as char;
        let comp_data = format!("{}{}{}{}{}{}", doc_no, doc_cd, dob, dob_cd, exp, &l2[27..43]);

        checksums.insert("document_number".into(), verify_check(doc_no, doc_cd, false));
        checksums.insert("birth_date".into(), verify_check(dob, dob_cd, false));
        checksums.insert("expiry_date".into(), verify_check(exp, exp_cd, false));
        checksums.insert("optional_data".into(), verify_check(opt, opt_cd, true));
        checksums.insert("composite".into(), verify_check(&comp_data, comp_cd, false));

        for (k, ok) in &checksums {
            if !ok {
                errors.push(format!("ICAO check digit failed for '{k}'."));
            }
        }
        let (surname, given_names) = clean_name(&l1[5..44]);
        let fields = Some(MrzFields {
            document_type: l1[0..2].trim_end_matches('<').to_string(),
            issuing_country: l1[2..5].trim_end_matches('<').to_string(),
            surname,
            given_names,
            document_number: doc_no.trim_end_matches('<').to_string(),
            nationality: nat.trim_end_matches('<').to_string(),
            birth_date: fmt_yymmdd(dob, false),
            sex: sex.to_string(),
            expiry_date: fmt_yymmdd(exp, true),
        });
        return ParseResult {
            valid: errors.is_empty(),
            mrz_format: "TD3".into(),
            corrected_lines: lines,
            corrections: fixes,
            checksums,
            errors,
            fields,
        };
    }

    // TD2 (Travel documents / IDs: 2 x 36)
    if lines.len() == 2 && lines[0].len() == 36 && lines[1].len() == 36 {
        repair_numeric_span(&mut lines, 1, 9, 10, "document_number_check", &mut fixes);
        repair_numeric_span(&mut lines, 1, 13, 20, "birth_date", &mut fixes);
        repair_numeric_span(&mut lines, 1, 21, 28, "expiry_date", &mut fixes);
        repair_numeric_span(&mut lines, 1, 35, 36, "composite_check", &mut fixes);

        let (l1, l2) = (&lines[0], &lines[1]);
        let doc_no = &l2[0..9];
        let doc_cd = l2.as_bytes()[9] as char;
        let nat = &l2[10..13];
        let dob = &l2[13..19];
        let dob_cd = l2.as_bytes()[19] as char;
        let sex = &l2[20..21];
        let exp = &l2[21..27];
        let exp_cd = l2.as_bytes()[27] as char;
        let comp_cd = l2.as_bytes()[35] as char;
        let comp_data = format!("{}{}{}{}{}{}", doc_no, doc_cd, dob, dob_cd, exp, &l2[27..35]);

        checksums.insert("document_number".into(), verify_check(doc_no, doc_cd, false));
        checksums.insert("birth_date".into(), verify_check(dob, dob_cd, false));
        checksums.insert("expiry_date".into(), verify_check(exp, exp_cd, false));
        checksums.insert("composite".into(), verify_check(&comp_data, comp_cd, false));

        for (k, ok) in &checksums {
            if !ok {
                errors.push(format!("ICAO check digit failed for '{k}'."));
            }
        }
        let (surname, given_names) = clean_name(&l1[5..36]);
        let fields = Some(MrzFields {
            document_type: l1[0..2].trim_end_matches('<').to_string(),
            issuing_country: l1[2..5].trim_end_matches('<').to_string(),
            surname,
            given_names,
            document_number: doc_no.trim_end_matches('<').to_string(),
            nationality: nat.trim_end_matches('<').to_string(),
            birth_date: fmt_yymmdd(dob, false),
            sex: sex.to_string(),
            expiry_date: fmt_yymmdd(exp, true),
        });
        return ParseResult {
            valid: errors.is_empty(),
            mrz_format: "TD2".into(),
            corrected_lines: lines,
            corrections: fixes,
            checksums,
            errors,
            fields,
        };
    }

    // TD1 (ID cards: 3 x 30)
    if lines.len() == 3 && lines.iter().all(|l| l.len() == 30) {
        repair_numeric_span(&mut lines, 0, 14, 15, "document_number_check", &mut fixes);
        repair_numeric_span(&mut lines, 1, 0, 7, "birth_date", &mut fixes);
        repair_numeric_span(&mut lines, 1, 8, 15, "expiry_date", &mut fixes);
        repair_numeric_span(&mut lines, 1, 29, 30, "composite_check", &mut fixes);

        let (l1, l2, l3) = (&lines[0], &lines[1], &lines[2]);
        let doc_no = &l1[5..14];
        let doc_cd = l1.as_bytes()[14] as char;
        let dob = &l2[0..6];
        let dob_cd = l2.as_bytes()[6] as char;
        let sex = &l2[7..8];
        let exp = &l2[8..14];
        let exp_cd = l2.as_bytes()[14] as char;
        let nat = &l2[15..18];
        let comp_cd = l2.as_bytes()[29] as char;
        let comp_data = format!("{}{}{}{}", &l1[5..30], &l2[0..7], &l2[8..15], &l2[18..29]);

        checksums.insert("document_number".into(), verify_check(doc_no, doc_cd, false));
        checksums.insert("birth_date".into(), verify_check(dob, dob_cd, false));
        checksums.insert("expiry_date".into(), verify_check(exp, exp_cd, false));
        checksums.insert("composite".into(), verify_check(&comp_data, comp_cd, false));

        for (k, ok) in &checksums {
            if !ok {
                errors.push(format!("ICAO check digit failed for '{k}'."));
            }
        }
        let (surname, given_names) = clean_name(l3);
        let fields = Some(MrzFields {
            document_type: l1[0..2].trim_end_matches('<').to_string(),
            issuing_country: l1[2..5].trim_end_matches('<').to_string(),
            surname,
            given_names,
            document_number: doc_no.trim_end_matches('<').to_string(),
            nationality: nat.trim_end_matches('<').to_string(),
            birth_date: fmt_yymmdd(dob, false),
            sex: sex.to_string(),
            expiry_date: fmt_yymmdd(exp, true),
        });
        return ParseResult {
            valid: errors.is_empty(),
            mrz_format: "TD1".into(),
            corrected_lines: lines,
            corrections: fixes,
            checksums,
            errors,
            fields,
        };
    }

    errors.push(format!(
        "Unsupported or unrecognized MRZ geometry ({} lines, lengths {:?}).",
        lines.len(),
        lines.iter().map(|l| l.len()).collect::<Vec<_>>()
    ));
    ParseResult {
        valid: false,
        mrz_format: "UNKNOWN".into(),
        corrected_lines: lines,
        corrections: fixes,
        checksums,
        errors,
        fields: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_td3_official_specimen() {
        let lines = vec![
            "P<UTOERIKSSON<<ANNA<MARIA<<<<<<<<<<<<<<<<<<<".into(),
            "L898902C36UTO7408122F1204159ZE184226B<<<<<10".into(),
        ];
        let res = parse_mrz(&lines);
        assert!(res.valid, "errors: {:?}", res.errors);
        assert_eq!(res.mrz_format, "TD3");
        let f = res.fields.unwrap();
        assert_eq!(f.surname, "ERIKSSON");
        assert_eq!(f.given_names, "ANNA MARIA");
        assert_eq!(f.document_number, "L898902C3");
    }

    #[test]
    fn test_td2_official_specimen() {
        let lines = vec![
            "I<UTOERIKSSON<<ANNA<MARIA<<<<<<<<<<<".into(),
            "D231458907UTO7408122F1204159<<<<<<<6".into(),
        ];
        let res = parse_mrz(&lines);
        assert!(res.valid, "errors: {:?}", res.errors);
        assert_eq!(res.mrz_format, "TD2");
        assert_eq!(res.fields.unwrap().document_number, "D23145890");
    }

    #[test]
    fn test_td1_official_specimen_and_ocr_repair() {
        let lines = vec![
            "I<UTOD231458907<<<<<<<<<<<<<<<".into(),
            "74O8122F1204159UTO<<<<<<<<<<<6".into(), // O instead of 0 in DOB
            "ERIKSSON<<ANNA<MARIA<<<<<<<<<<".into(),
        ];
        let res = parse_mrz(&lines);
        assert!(res.valid, "errors: {:?}", res.errors);
        assert_eq!(res.mrz_format, "TD1");
        assert_eq!(res.corrections.len(), 1);
        assert_eq!(res.fields.unwrap().birth_date, "1974-08-12");
    }

    #[test]
    fn test_invalid_composite_rejected() {
        let lines = vec![
            "I<HUN000000XX<0<<<<<<<<<<<<<<<".into(),
            "7906307F2806309HUN<<<<<<<<<<<2".into(),
            "SZEPENE<KISS<<ROZALIA<<<<<<<<<".into(),
        ];
        let res = parse_mrz(&lines);
        assert!(!res.valid);
        assert_eq!(res.mrz_format, "TD1");
        assert_eq!(res.checksums.get("composite"), Some(&false));
    }
}
