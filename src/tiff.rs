//! A bounded reader of TIFF image file directories (classic TIFF and BigTIFF, either
//! byte order): enough to read a scan's tags and a DNG's raw directory without
//! trusting any size the file states. Pixel data of ordinary pages is decoded by
//! the `image` crate; only DNG raw strips are read here.
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::Path;

/// TIFF field types this reader interprets.
pub mod kind {
    pub const BYTE: u16 = 1;
    pub const ASCII: u16 = 2;
    pub const SHORT: u16 = 3;
    pub const LONG: u16 = 4;
    pub const RATIONAL: u16 = 5;
    pub const UNDEFINED: u16 = 7;
    pub const LONG8: u16 = 16;
    pub const IFD: u16 = 13;
    pub const IFD8: u16 = 18;
}

/// Tags read by name.
pub mod tag {
    pub const NEW_SUBFILE_TYPE: u16 = 254;
    pub const WIDTH: u16 = 256;
    pub const HEIGHT: u16 = 257;
    pub const BITS: u16 = 258;
    pub const COMPRESSION: u16 = 259;
    pub const PHOTOMETRIC: u16 = 262;
    pub const STRIP_OFFSETS: u16 = 273;
    pub const ORIENTATION: u16 = 274;
    pub const SAMPLES: u16 = 277;
    pub const STRIP_BYTES: u16 = 279;
    pub const PLANAR: u16 = 284;
    pub const SOFTWARE: u16 = 305;
    pub const TILE_WIDTH: u16 = 322;
    pub const SUB_IFDS: u16 = 330;
    pub const SAMPLE_FORMAT: u16 = 339;
    pub const XMP: u16 = 700;
    pub const ICC_PROFILE: u16 = 34675;
    pub const DNG_VERSION: u16 = 50706;
}

/// Most entries a directory may list: tags are numbered by a u16, each listed once.
const MAX_ENTRIES: u64 = u16::MAX as u64;
/// Most bytes one value is read into memory as.
pub const MAX_VALUE: u64 = 1 << 24;

/// One directory entry: its type, count, and the raw bytes of its value field (the
/// value itself when it fits, else the offset of it).
#[derive(Debug, Clone)]
pub struct Entry {
    pub kind: u16,
    pub count: u64,
    field: [u8; 8],
}

/// An open TIFF file.
pub struct Tiff {
    file: BufReader<File>,
    pub little: bool,
    pub big: bool,
    /// The first directory's offset.
    pub first: u64,
    len: u64,
}

/// A directory: its entries by tag, and the next directory's offset (0 for none).
pub struct Ifd {
    pub entries: BTreeMap<u16, Entry>,
    pub next: u64,
}

impl Tiff {
    /// Opens the TIFF at `path`; `Ok(None)` when the file isn't a TIFF.
    pub fn open(path: &Path) -> std::io::Result<Option<Self>> {
        let file = File::open(path)?;
        let len = file.metadata()?.len();
        let mut file = BufReader::new(file);
        let mut head = [0u8; 16];
        if file.read_exact(&mut head[..8]).is_err() {
            return Ok(None);
        }
        let little = match &head[..2] {
            b"II" => true,
            b"MM" => false,
            _ => return Ok(None),
        };
        let mut tiff = Self {
            file,
            little,
            big: false,
            first: 0,
            len,
        };
        match tiff.u16(&head[2..4]) {
            42 => tiff.first = u64::from(tiff.u32(&head[4..8])),
            43 => {
                if tiff.u16(&head[4..6]) != 8 || tiff.file.read_exact(&mut head[8..16]).is_err() {
                    return Ok(None);
                }
                tiff.big = true;
                tiff.first = tiff.u64(&head[8..16]);
            }
            _ => return Ok(None),
        }
        Ok(Some(tiff))
    }

    pub fn u16(&self, b: &[u8]) -> u16 {
        let b = [b[0], b[1]];
        if self.little {
            u16::from_le_bytes(b)
        } else {
            u16::from_be_bytes(b)
        }
    }

    pub fn u32(&self, b: &[u8]) -> u32 {
        let b = [b[0], b[1], b[2], b[3]];
        if self.little {
            u32::from_le_bytes(b)
        } else {
            u32::from_be_bytes(b)
        }
    }

    pub fn u64(&self, b: &[u8]) -> u64 {
        let mut a = [0u8; 8];
        a.copy_from_slice(&b[..8]);
        if self.little {
            u64::from_le_bytes(a)
        } else {
            u64::from_be_bytes(a)
        }
    }

    /// The directory at `offset`; `None` when it can't be read whole.
    pub fn ifd(&mut self, offset: u64) -> Option<Ifd> {
        if offset == 0 || offset >= self.len {
            return None;
        }
        self.file.seek(SeekFrom::Start(offset)).ok()?;
        let count = if self.big {
            let mut n = [0u8; 8];
            self.file.read_exact(&mut n).ok()?;
            self.u64(&n)
        } else {
            let mut n = [0u8; 2];
            self.file.read_exact(&mut n).ok()?;
            u64::from(self.u16(&n))
        };
        if count > MAX_ENTRIES {
            return None;
        }
        let size = if self.big { 20 } else { 12 };
        let mut entries = BTreeMap::new();
        let mut raw = [0u8; 20];
        for _ in 0..count {
            self.file.read_exact(&mut raw[..size]).ok()?;
            let tag = self.u16(&raw[0..2]);
            let kind = self.u16(&raw[2..4]);
            let (count, field) = if self.big {
                let mut field = [0u8; 8];
                field.copy_from_slice(&raw[12..20]);
                (self.u64(&raw[4..12]), field)
            } else {
                let mut field = [0u8; 8];
                field[..4].copy_from_slice(&raw[8..12]);
                (u64::from(self.u32(&raw[4..8])), field)
            };
            entries.insert(tag, Entry { kind, count, field });
        }
        let next = if self.big {
            let mut n = [0u8; 8];
            self.file
                .read_exact(&mut n)
                .map(|_| self.u64(&n))
                .unwrap_or(0)
        } else {
            let mut n = [0u8; 4];
            self.file
                .read_exact(&mut n)
                .map(|_| u64::from(self.u32(&n)))
                .unwrap_or(0)
        };
        Some(Ifd { entries, next })
    }

    fn size_of(kind: u16) -> Option<u64> {
        Some(match kind {
            kind::BYTE | kind::ASCII | kind::UNDEFINED => 1,
            kind::SHORT => 2,
            kind::LONG | kind::IFD => 4,
            kind::RATIONAL | kind::LONG8 | kind::IFD8 => 8,
            _ => return None,
        })
    }

    /// An entry's value bytes, at most `limit` of them; `None` when larger, of an
    /// unknown type, or out of the file.
    pub fn bytes(&mut self, e: &Entry, limit: u64) -> Option<Vec<u8>> {
        let len = e.count.checked_mul(Self::size_of(e.kind)?)?;
        if len > limit.min(MAX_VALUE) {
            return None;
        }
        let inline = if self.big { 8 } else { 4 };
        if len <= inline {
            return Some(e.field[..len as usize].to_vec());
        }
        let offset = if self.big {
            self.u64(&e.field)
        } else {
            u64::from(self.u32(&e.field))
        };
        if offset.checked_add(len)? > self.len {
            return None;
        }
        self.file.seek(SeekFrom::Start(offset)).ok()?;
        let mut out = vec![0u8; len as usize];
        self.file.read_exact(&mut out).ok()?;
        Some(out)
    }

    /// An unsigned integer entry's values (BYTE, SHORT, LONG, LONG8, IFD, IFD8), at
    /// most `limit` of them.
    pub fn numbers(&mut self, e: &Entry, limit: u64) -> Option<Vec<u64>> {
        let size = match e.kind {
            kind::BYTE => 1,
            kind::SHORT => 2,
            kind::LONG | kind::IFD => 4,
            kind::LONG8 | kind::IFD8 => 8,
            _ => return None,
        };
        if e.count > limit {
            return None;
        }
        let bytes = self.bytes(e, limit.saturating_mul(size))?;
        Some(
            bytes
                .chunks_exact(size as usize)
                .map(|c| match size {
                    1 => u64::from(c[0]),
                    2 => u64::from(self.u16(c)),
                    4 => u64::from(self.u32(c)),
                    _ => self.u64(c),
                })
                .collect(),
        )
    }

    /// An entry's first unsigned value.
    pub fn number(&mut self, ifd: &Ifd, tag: u16) -> Option<u64> {
        let e = ifd.entries.get(&tag)?;
        self.numbers(e, 1 << 16)?.first().copied()
    }

    /// An ASCII entry's text, up to its first NUL, at most `limit` bytes.
    pub fn ascii(&mut self, e: &Entry, limit: u64) -> Option<String> {
        if e.kind != kind::ASCII {
            return None;
        }
        let bytes = self.bytes(e, limit)?;
        let end = bytes.iter().position(|b| *b == 0).unwrap_or(bytes.len());
        String::from_utf8(bytes[..end].to_vec()).ok()
    }

    /// Reads `len` bytes at `offset` into `out`, refusing a range past the file's end.
    pub fn read_at(&mut self, offset: u64, out: &mut [u8]) -> std::io::Result<()> {
        let end = offset.checked_add(out.len() as u64);
        if end.is_none_or(|end| end > self.len) {
            return Err(std::io::Error::new(
                std::io::ErrorKind::UnexpectedEof,
                "a strip lies past the end of the file",
            ));
        }
        self.file.seek(SeekFrom::Start(offset))?;
        self.file.read_exact(out)
    }

    /// How many directories the main chain holds, up to `limit`.
    pub fn pages(&mut self, limit: usize) -> usize {
        let mut offset = self.first;
        let mut seen = Vec::new();
        while seen.len() < limit && !seen.contains(&offset) {
            let Some(ifd) = self.ifd(offset) else { break };
            seen.push(offset);
            offset = ifd.next;
        }
        seen.len()
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// A little-endian classic TIFF directory with `entries` (tag, kind, count,
    /// value bytes); values longer than 4 bytes go after the directory.
    pub(crate) fn build(entries: &[(u16, u16, u32, Vec<u8>)], tail: &[u8]) -> Vec<u8> {
        let mut out = b"II*\0".to_vec();
        out.extend_from_slice(&8u32.to_le_bytes());
        let dir_len = 2 + entries.len() * 12 + 4;
        let mut extra = Vec::new();
        let base = 8 + dir_len;
        out.extend_from_slice(&(entries.len() as u16).to_le_bytes());
        let mut sorted = entries.to_vec();
        sorted.sort_by_key(|e| e.0);
        for (tag, kind, count, value) in &sorted {
            out.extend_from_slice(&tag.to_le_bytes());
            out.extend_from_slice(&kind.to_le_bytes());
            out.extend_from_slice(&count.to_le_bytes());
            if value.len() <= 4 {
                let mut v = value.clone();
                v.resize(4, 0);
                out.extend_from_slice(&v);
            } else {
                out.extend_from_slice(&((base + extra.len()) as u32).to_le_bytes());
                extra.extend_from_slice(value);
                if extra.len() % 2 == 1 {
                    extra.push(0);
                }
            }
        }
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&extra);
        out.extend_from_slice(tail);
        out
    }

    #[test]
    fn entries_read_inline_and_by_offset_and_sizes_are_bounded() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("t.tif");
        let text = b"SilverFast 9\0".to_vec();
        std::fs::write(
            &path,
            build(
                &[
                    (tag::WIDTH, kind::SHORT, 1, 640u16.to_le_bytes().to_vec()),
                    (tag::SOFTWARE, kind::ASCII, text.len() as u32, text.clone()),
                    (tag::BITS, kind::SHORT, 3, [16u8, 0, 16, 0, 16, 0].to_vec()),
                ],
                &[],
            ),
        )
        .unwrap();
        let mut tiff = Tiff::open(&path).unwrap().unwrap();
        let first = tiff.first;
        let ifd = tiff.ifd(first).unwrap();
        assert_eq!(tiff.number(&ifd, tag::WIDTH), Some(640));
        let bits = ifd.entries[&tag::BITS].clone();
        assert_eq!(tiff.numbers(&bits, 8).unwrap(), [16, 16, 16]);
        assert_eq!(tiff.numbers(&bits, 2), None, "more values than allowed");
        let software = ifd.entries[&tag::SOFTWARE].clone();
        assert_eq!(tiff.ascii(&software, 64).as_deref(), Some("SilverFast 9"));
        assert_eq!(tiff.ascii(&software, 4), None, "longer than allowed");
        assert_eq!(tiff.pages(8), 1);
    }

    #[test]
    fn a_value_past_the_end_or_overflowing_is_refused() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("t.tif");
        let mut bytes = build(&[(tag::XMP, kind::BYTE, 4, vec![1, 2, 3, 4])], &[]);
        // Rewrite the count to claim a value far past the file's end.
        bytes[8 + 2 + 4..8 + 2 + 8].copy_from_slice(&1000u32.to_le_bytes());
        std::fs::write(&path, &bytes).unwrap();
        let mut tiff = Tiff::open(&path).unwrap().unwrap();
        let first = tiff.first;
        let ifd = tiff.ifd(first).unwrap();
        let e = ifd.entries[&tag::XMP].clone();
        assert_eq!(tiff.bytes(&e, 1 << 20), None);
        let huge = Entry {
            kind: kind::LONG8,
            count: u64::MAX,
            field: [0; 8],
        };
        assert_eq!(tiff.bytes(&huge, u64::MAX), None, "count × size overflows");
        let mut out = [0u8; 4];
        assert!(tiff.read_at(u64::MAX - 1, &mut out).is_err());
    }

    #[test]
    fn a_file_that_is_not_a_tiff_is_none() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("t.png");
        std::fs::write(&path, b"\x89PNG\r\n\x1a\n").unwrap();
        assert!(Tiff::open(&path).unwrap().is_none());
    }
}
