//! What a scan's file says of its samples: SilverFast's HDR and HDRi scans
//! (`Software` SilverFast, XMP `LSI/` `HDRScan="Yes"`, `Gamma="1"`) hold raw scanner
//! values in 16 bits, linear, with no ICC profile. Only the file's top-level facts
//! count: SilverFast also embeds a snapshot of its scan settings
//! (`OriginalScanFrame`), which contradicts the file it is in (8 bits, no HDR and an
//! output gamma of 2.2 inside 16-bit HDR scans), so it is never read.
//!
//! One XMP reader serves every fact ([`lsi_properties`]): the image's `LSI/`
//! properties under an `x:xmpmeta` or `x:xapmeta` wrapper (or a bare `rdf:RDF`), as
//! attributes or as elements of plain text, trimmed.
use crate::tiff::{Ifd, Tiff, kind, tag};

/// SilverFast's XMP namespace.
const LSI: &str = "LSI/";
/// The most XMP read, in bytes: SilverFast's packet, settings snapshot included, is
/// about 150 KB. A larger tag is refused by its size, before it is read.
const XMP_LIMIT: u64 = 1 << 20;
/// The longest `Software` read, in bytes: SilverFast's is about 40.
const SOFTWARE_LIMIT: u64 = 1024;

/// What the first page of a TIFF (or DNG) says of its samples.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ScanFacts {
    /// The page's `Software`, when it reads within its limit.
    pub software: Option<String>,
    /// Whether the page lists an ICC profile tag at all (even one whose bytes don't
    /// read: the file says a profile describes its samples).
    pub icc_profile: bool,
    /// Whether the XMP declares an HDR scan's linear samples ([`declares_linear`]).
    pub linear: bool,
    /// The image's `LSI/` `Negative` property, as `Yes` or `No`.
    pub negative: Option<bool>,
}

impl ScanFacts {
    /// Whether the file's `Software` names SilverFast.
    pub fn silverfast(&self) -> bool {
        self.software
            .as_deref()
            .is_some_and(|s| s.trim_start().starts_with("SilverFast"))
    }

    /// Why the file is outside the strict input contract (a SilverFast scan, declared
    /// linear, of a negative, with no ICC profile); empty when it is within it.
    pub fn contract_failures(&self) -> Vec<String> {
        let mut out = Vec::new();
        if !self.silverfast() {
            out.push("its Software is not SilverFast".to_string());
        }
        if self.icc_profile {
            out.push("it has an ICC profile, so its samples are not raw scanner values".into());
        }
        if !self.linear {
            out.push(
                "its XMP does not declare a linear HDR scan (LSI HDRScan=\"Yes\", Gamma=\"1\")"
                    .into(),
            );
        }
        if self.negative != Some(true) {
            out.push("its XMP does not declare a negative (LSI Negative=\"Yes\")".into());
        }
        out
    }
}

/// [`ScanFacts`] of the directory `ifd` of `tiff`.
pub fn facts(tiff: &mut Tiff, ifd: &Ifd) -> ScanFacts {
    let software = ifd
        .entries
        .get(&tag::SOFTWARE)
        .and_then(|e| tiff.ascii(e, SOFTWARE_LIMIT));
    let xmp = ifd
        .entries
        .get(&tag::XMP)
        .filter(|e| matches!(e.kind, kind::BYTE | kind::UNDEFINED))
        .and_then(|e| tiff.bytes(e, XMP_LIMIT));
    let xmp = xmp.as_deref().unwrap_or_default();
    let negative = lsi_attribute(xmp, "Negative").and_then(|v| match v.as_str() {
        "Yes" => Some(true),
        "No" => Some(false),
        _ => None,
    });
    ScanFacts {
        software,
        icc_profile: ifd.entries.contains_key(&tag::ICC_PROFILE),
        linear: declares_linear(xmp),
        negative,
    }
}

/// The value of the image's `LSI/` property `name` (where SilverFast writes its
/// top-level facts), read as [`lsi_properties`] reads them: as an attribute or as an
/// element of plain text, trimmed; `None` when it is absent or given twice
/// differently.
pub fn lsi_attribute(packet: &[u8], name: &str) -> Option<String> {
    let mut fact = Fact::Absent;
    for (n, v) in lsi_properties(packet)? {
        if n == name {
            fact.give(&v);
        }
    }
    match fact {
        Fact::Given(v) => Some(v),
        _ => None,
    }
}

/// Whether the XMP `packet` declares an HDR scan's linear samples: its image's
/// `LSI/` properties `HDRScan` is `Yes` and `Gamma` is 1, and `GammaMakernotes`, if
/// given, is 1 too. A property given twice must say the same each time; a packet
/// that isn't XML declares nothing. Only the image's own properties are read: those
/// of each `rdf:Description` of the packet's `rdf:RDF`, as attributes or as elements
/// of plain text. That `rdf:RDF` is the packet's root or the root `x:xmpmeta`
/// wrapper's child; one nested anywhere else (inside a property) is not the image's.
pub fn declares_linear(packet: &[u8]) -> bool {
    let Some(properties) = lsi_properties(packet) else {
        return false;
    };
    let mut facts = Facts::default();
    for (name, value) in &properties {
        facts.give(name, value);
    }
    facts.linear()
}

/// The image's own `LSI/` properties, in order, as (name, value): those of each
/// `rdf:Description` of the packet's `rdf:RDF`, as attributes or as elements of plain
/// text (a structure or an array gives an empty value, which no fact takes). That
/// `rdf:RDF` is the packet's root or the child of its root `x:xmpmeta` (or, as early
/// XMP wrote, `x:xapmeta`) wrapper; one nested anywhere else is not the image's.
/// `None` when the packet isn't XML or holds no such `rdf:RDF`.
pub fn lsi_properties(packet: &[u8]) -> Option<Vec<(String, String)>> {
    const RDF: &str = "http://www.w3.org/1999/02/22-rdf-syntax-ns#";
    const META: &str = "adobe:ns:meta/";
    let text = std::str::from_utf8(packet).ok()?;
    let doc = roxmltree::Document::parse(text.trim_end_matches('\0')).ok()?;
    let root = doc.root_element();
    let rdf = match root.has_tag_name((RDF, "RDF")) {
        true => root,
        false if root.has_tag_name((META, "xmpmeta")) || root.has_tag_name((META, "xapmeta")) => {
            root.children().find(|n| n.has_tag_name((RDF, "RDF")))?
        }
        false => return None,
    };
    let mut out = Vec::new();
    for description in rdf
        .children()
        .filter(|n| n.has_tag_name((RDF, "Description")))
    {
        for a in description.attributes() {
            if a.namespace() == Some(LSI) {
                out.push((a.name().to_owned(), a.value().to_owned()));
            }
        }
        for property in description.children().filter(|n| n.is_element()) {
            let name = property.tag_name();
            if name.namespace() != Some(LSI) {
                continue;
            }
            let plain = !property.children().any(|c| c.is_element())
                && !property.attributes().any(|a| a.namespace() == Some(RDF));
            let value: String = match plain {
                true => property
                    .children()
                    .filter_map(|c| c.is_text().then(|| c.text()).flatten())
                    .collect(),
                false => String::new(),
            };
            out.push((name.name().to_owned(), value));
        }
    }
    Some(out)
}

/// The `LSI/` properties the declaration is made of, as given.
#[derive(Default)]
struct Facts {
    hdr_scan: Fact,
    gamma: Fact,
    maker_notes_gamma: Fact,
}

/// A property's value; `Contradicted` when it was given more than once, differently.
#[derive(Default, PartialEq)]
enum Fact {
    #[default]
    Absent,
    Given(String),
    Contradicted,
}

impl Fact {
    fn give(&mut self, value: &str) {
        let value = value.trim();
        *self = match std::mem::take(self) {
            Fact::Absent => Fact::Given(value.to_owned()),
            Fact::Given(was) if was == value => Fact::Given(was),
            _ => Fact::Contradicted,
        };
    }
    /// Whether the value is the number 1.
    fn is_one(&self) -> bool {
        matches!(self, Fact::Given(v) if v.parse::<f64>().is_ok_and(|g| g == 1.))
    }
}

impl Facts {
    fn give(&mut self, name: &str, value: &str) {
        match name {
            "HDRScan" => self.hdr_scan.give(value),
            "Gamma" => self.gamma.give(value),
            "GammaMakernotes" => self.maker_notes_gamma.give(value),
            _ => {}
        }
    }
    fn linear(&self) -> bool {
        self.hdr_scan == Fact::Given("Yes".into())
            && self.gamma.is_one()
            && (self.maker_notes_gamma == Fact::Absent || self.maker_notes_gamma.is_one())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn packet(wrapper: &str, description: &str) -> Vec<u8> {
        format!(
            r#"<x:{wrapper} xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description xmlns:Silverfast="LSI/" {description}</rdf:Description></rdf:RDF></x:{wrapper}>"#
        )
        .into_bytes()
    }

    /// The negative fact reads as the linear declaration does: as an attribute or an
    /// element, under either wrapper, trimmed.
    #[test]
    fn the_negative_fact_reads_like_the_linear_declaration() {
        for wrapper in ["xmpmeta", "xapmeta"] {
            let attr = packet(wrapper, r#"Silverfast:Negative=" Yes ">"#);
            assert_eq!(lsi_attribute(&attr, "Negative").as_deref(), Some("Yes"));
            let element = packet(
                wrapper,
                "><Silverfast:Negative>\n  No\n</Silverfast:Negative>",
            );
            assert_eq!(lsi_attribute(&element, "Negative").as_deref(), Some("No"));
            let linear = packet(
                wrapper,
                "><Silverfast:HDRScan>Yes</Silverfast:HDRScan><Silverfast:Gamma> 1 </Silverfast:Gamma>",
            );
            assert!(declares_linear(&linear));
        }
        let both = packet(
            "xmpmeta",
            r#"Silverfast:Negative="Yes"><Silverfast:Negative>No</Silverfast:Negative>"#,
        );
        assert_eq!(lsi_attribute(&both, "Negative"), None);
        let agreeing = packet(
            "xmpmeta",
            r#"Silverfast:Negative="Yes"><Silverfast:Negative>Yes</Silverfast:Negative>"#,
        );
        assert_eq!(lsi_attribute(&agreeing, "Negative").as_deref(), Some("Yes"));
        assert_eq!(lsi_attribute(b"not xml", "Negative"), None);
        assert_eq!(
            lsi_attribute(
                &packet("other", r#"Silverfast:Negative="Yes">"#),
                "Negative"
            ),
            None
        );
    }
}
