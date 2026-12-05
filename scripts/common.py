"""Shared paths, Pydantic v2 target schema, masking, hashing, and Hangzhou admin helpers."""
from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RAW_CSV = DATA_DIR / "330100_clean.csv"
GAZETTEER_DIR = DATA_DIR / "gazetteer"
INTERIM_DIR = DATA_DIR / "interim"
DATASETS_DIR = DATA_DIR / "datasets"
EVAL_DIR = DATA_DIR / "eval"
OUTPUTS_DIR = ROOT / "outputs"

ADMIN_TREE_PATH = GAZETTEER_DIR / "hz_admin_tree_2026.json"
ALIAS_RULES_PATH = GAZETTEER_DIR / "admin_alias_rules_v1.json"
UNKNOWN_SIGNALS_PATH = GAZETTEER_DIR / "unknown_admin_signals.jsonl"
DUCKDB_PATH = GAZETTEER_DIR / "hz_road_aoi_seed.duckdb"
FAISS_INDEX_PATH = GAZETTEER_DIR / "hz_aoi_index.faiss"

ValidityLabel = Literal[
    "VALID_DELIVERABLE",
    "FUZZY_MISSING_DETAIL",
    "FAKE_BRUSHING_SUSPECT",
    "NON_ADDRESS_NOTE",
    "ADMIN_CONFLICT",
]


class AdminNorm(BaseModel):
    province: str = ""
    city: str = ""
    district: str = ""
    township: str = ""


class AddressNormOutput(BaseModel):
    admin_norm: AdminNorm = Field(default_factory=AdminNorm)
    pure_address: str = ""
    canonical_aoi: str = ""
    detail_room: str = ""
    extracted_station: str = ""
    extracted_instruction: str = ""
    extracted_pii: str = ""
    validity_label: ValidityLabel = "VALID_DELIVERABLE"


# ---------------------------------------------------------------------------
# Basic lossless text normalization
# ---------------------------------------------------------------------------
INVISIBLE_RE = re.compile(r"[\t\r\n\u200b\u200c\u200d\ufeff\u00a0]+")
MULTI_SPACE_RE = re.compile(r"\s+")
DUP_PREFIX_RE = re.compile(
    r"(浙江省|杭州市|[\u4e00-\u9fa5]{2,5}(?:区|县|市|街道|镇|乡))\1+"
)
DUP_CITY_DIST_RE = re.compile(
    r"(浙江省杭州市[\u4e00-\u9fa5]{2,4}(?:区|县|市))(?:杭州市)?([\u4e00-\u9fa5]{2,4}(?:区|县|市))"
)


def normalize_text_lossless(text: str | None) -> str:
    """Lossless normalization: full-width -> half-width, remove invisible chars, dedupe repeated admin prefixes."""
    if not text:
        return ""
    s = unicodedata.normalize("NFKC", str(text))
    s = INVISIBLE_RE.sub(" ", s)
    s = MULTI_SPACE_RE.sub(" ", s).strip()
    # Remove spaces between CJK characters (common in waybill exports like "新街镇 桥南鸿达路")
    s = re.sub(r"(?<=[\u4e00-\u9fa5])\s+(?=[\u4e00-\u9fa5A-Za-z0-9])", "", s)
    s = re.sub(r"(?<=[A-Za-z0-9])\s+(?=[\u4e00-\u9fa5])", "", s)
    # Deduplicate consecutive repeated admin tokens, e.g., 杭州市萧山区杭州市萧山区 / 潮鸣街道潮鸣街道
    for _ in range(3):
        s_new = re.sub(r"(杭州市[\u4e00-\u9fa5]{2,4}(?:区|县|市))\1+", r"\1", s)
        s_new = DUP_PREFIX_RE.sub(r"\1", s_new)
        if s_new == s:
            break
        s = s_new
    return s


# ---------------------------------------------------------------------------
# Hangzhou Admin Tree & Alias Rules Engine (Contract with Project 1)
# ---------------------------------------------------------------------------
class HangzhouAdminEngine:
    def __init__(self) -> None:
        with open(ADMIN_TREE_PATH, "r", encoding="utf-8") as f:
            self.tree = json.load(f)
        with open(ALIAS_RULES_PATH, "r", encoding="utf-8") as f:
            self.alias_contract = json.load(f)

        self.district_to_adcode: dict[str, str] = {}
        self.adcode_to_district: dict[str, str] = {}
        self.valid_townships: dict[str, set[str]] = {}
        self.township_to_districts: dict[str, list[str]] = {}

        for dist, info in self.tree["districts"].items():
            adcode = info["adcode"]
            self.district_to_adcode[dist] = adcode
            self.adcode_to_district[adcode] = dist
            towns = set(info["townships"])
            self.valid_townships[dist] = towns
            for t in towns:
                self.township_to_districts.setdefault(t, []).append(dist)

        self.direct_district_map: dict[str, str] = {}
        self.cond_district_map: dict[str, dict[str, str]] = {}
        self.direct_township_map: dict[tuple[str, str], str] = {}
        self.split_ambiguous_districts: set[str] = set()

        for rule in self.alias_contract["rules"]:
            rtype = rule["rule_type"]
            level = rule["level"]
            if rtype == "DIRECT_RENAME" and level == "district":
                self.direct_district_map[rule["old_name"]] = rule["new_name"]
            elif rtype == "CONDITIONAL_BY_CHILD" and level == "district":
                cmap = self.cond_district_map.setdefault(rule["old_name"], {})
                for grp in rule["child_mapping"]:
                    for child in grp["child_names"]:
                        cmap[child] = grp["new_name"]
            elif rtype == "DIRECT_RENAME" and level == "township":
                parent_dist = self.adcode_to_district.get(rule["parent_adcode"], "")
                if parent_dist:
                    self.direct_township_map[(parent_dist, rule["old_name"])] = rule["new_name"]
            elif rtype == "SPLIT_AMBIGUOUS" and level == "district":
                self.split_ambiguous_districts.add(rule["old_name"])

    def upgrade_admin(
        self,
        district: str | None,
        township: str | None,
        address_text: str = "",
    ) -> tuple[str, str, str]:
        """
        Apply Project 1 contract rules to upgrade legacy Hangzhou admin divisions.
        Returns: (new_district, new_township, upgrade_tag)
        upgrade_tag in {"", "FIXED_SHIFT", "DIRECT_RENAME", "CONDITIONAL_BY_CHILD", "SPLIT_AMBIGUOUS_KEPT", "NON_HZ_DISTRICT"}
        """
        d = (district or "").strip()
        t = (township or "").strip()
        tag = ""

        # Handle shifted district == '浙江省杭州市'
        if d in ("浙江省杭州市", "杭州市", ""):
            # Try to recover district from address text or unique township
            for std_d in self.valid_townships:
                if std_d in address_text:
                    d = std_d
                    tag = "FIXED_SHIFT"
                    break
            if (not d or d in ("浙江省杭州市", "杭州市")) and t in self.township_to_districts:
                cands = self.township_to_districts[t]
                if len(cands) == 1:
                    d = cands[0]
                    tag = "FIXED_SHIFT"

        # Handle short forms like '建德' / '安县'
        if d == "建德":
            d, tag = "建德市", "DIRECT_RENAME"
        elif d == "安县":
            d, tag = "淳安县", "DIRECT_RENAME"

        # 1. CONDITIONAL_BY_CHILD on district
        if d in self.cond_district_map:
            cmap = self.cond_district_map[d]
            matched_child = None
            if t in cmap:
                matched_child = t
            else:
                for child_name in cmap:
                    if child_name in address_text:
                        matched_child = child_name
                        break
            if matched_child:
                d = cmap[matched_child]
                tag = "CONDITIONAL_BY_CHILD"
            elif d in self.split_ambiguous_districts:
                # Per contract: SPLIT_AMBIGUOUS must NOT blindly replace when child is unknown
                tag = "SPLIT_AMBIGUOUS_KEPT"

        # 2. DIRECT_RENAME on district
        if d in self.direct_district_map:
            d = self.direct_district_map[d]
            tag = "DIRECT_RENAME"

        # 3. DIRECT_RENAME on township (scoped by parent district!)
        if (d, t) in self.direct_township_map:
            t = self.direct_township_map[(d, t)]
            tag = tag or "DIRECT_RENAME"

        # 4. Also check if township is missing/buxiang but present in address_text under valid district
        if d in self.valid_townships and (not t or "不详" in t):
            for valid_t in self.valid_townships[d]:
                if valid_t in address_text:
                    t = valid_t
                    tag = tag or "RECOVERED_TOWNSHIP"
                    break

        if d and d not in self.valid_townships and d not in self.split_ambiguous_districts:
            tag = "NON_HZ_DISTRICT"

        return d, t, tag

    def is_valid_pair(self, district: str, township: str) -> bool:
        if district not in self.valid_townships:
            return False
        if not township:
            return False
        return township in self.valid_townships[district]


# ---------------------------------------------------------------------------
# Road + house number extraction & deterministic anti-leakage split key
# ---------------------------------------------------------------------------
ROAD_NO_RE = re.compile(
    r"([\u4e00-\u9fa5A-Za-z0-9]{1,14}(?:大道|大街|公路|马路|东路|西路|南路|北路|中路|支路|直街|横街|正街|路|街|巷|弄|道|胡同|村))\s*(\d{1,5}(?:-\d{1,4})?号)?"
)


def extract_road_no(address: str) -> tuple[str, str]:
    """Extract primary (road_name, road_no) from address. Returns ('', '') if none."""
    if not address:
        return "", ""
    # Strip leading province/city/district/township to avoid matching "街道" as "道"
    body = re.sub(
        r"^(?:浙江省)?(?:杭州市)?(?:[\u4e00-\u9fa5]{2,4}(?:区|县|市))?(?:[\u4e00-\u9fa5]{2,5}(?:街道|镇|乡))?",
        "",
        address,
    )
    m = ROAD_NO_RE.search(body)
    if not m:
        return "", ""
    road = m.group(1) or ""
    no = m.group(2) or ""
    return road, f"{road}{no}" if no else road


def compute_split_key(district: str, road_no: str, fallback_text: str = "") -> str:
    """Deterministic SHA-1 prefix for leakage-free group splitting by (district, road_no)."""
    d = (district or "UNKNOWN").strip()
    r = (road_no or "").strip()
    if not r:
        # Fallback to normalized first 12 chars of body so near-duplicates stay together
        r = fallback_text[:12] if fallback_text else "NO_ROAD"
    raw = f"{d}|{r}".encode("utf-8")
    return hashlib.sha1(raw).hexdigest()[:16]


# ---------------------------------------------------------------------------
# Structure-Preserving PII Masking (Phase 0 Security Red Line)
# ---------------------------------------------------------------------------
PHONE_RE = re.compile(r"(?<!\d)(1[3-9]\d{9})(?!\d)")
EXT_RE = re.compile(r"(转\s*)(\d{3,6})(?!\d)")
LANDLINE_RE = re.compile(r"(?<!\d)(0\d{2,3}[-\s]?\d{7,8})(?!\d)")
NAME_RECEIVER_RE = re.compile(r"([\u4e00-\u9fa5]{2,3})(收|先生|女士|小姐|老板)(?=$|[\s,，。;；)）])")

FAKE_SURNAMES = ["陈", "李", "王", "张", "刘", "赵", "周", "吴", "郑", "孙", "林", "何"]
FAKE_GIVEN = ["明", "芳", "伟", "静", "磊", "敏", "强", "丽", "军", "燕", "涛", "霞"]


def mask_pii_structure_preserving(text: str) -> str:
    """
    Replace real phone numbers, virtual extensions, landlines, and receiver names
    with deterministic same-length synthetic equivalents so privacy is protected
    while preserving token structure for LLM stripping training.
    """
    if not text:
        return ""

    def _mask_phone(m: re.Match) -> str:
        orig = m.group(1)
        h = int(hashlib.md5(orig.encode("utf-8")).hexdigest()[:8], 16)
        return f"139{h % 100000000:08d}"

    def _mask_ext(m: re.Match) -> str:
        prefix, digits = m.group(1), m.group(2)
        h = int(hashlib.md5(digits.encode("utf-8")).hexdigest()[:6], 16)
        fake = str(h % (10 ** len(digits))).zfill(len(digits))
        return f"{prefix}{fake}"

    def _mask_landline(m: re.Match) -> str:
        orig = m.group(1)
        if "-" in orig:
            area, num = orig.split("-", 1)
            return f"{area}-8000{len(num) * '1'[:max(0, len(num)-4)]}"[:len(orig)]
        return "057180001234"[:len(orig)]

    def _mask_name(m: re.Match) -> str:
        name, suffix = m.group(1), m.group(2)
        # Do not mask common non-name words ending before 收/店
        if any(k in name for k in ("扫码", "拒", "代", "签", "退", "快", "邮", "驿", "超", "门", "店", "货")):
            return m.group(0)
        h = int(hashlib.md5(name.encode("utf-8")).hexdigest()[:6], 16)
        fake = FAKE_SURNAMES[h % len(FAKE_SURNAMES)] + FAKE_GIVEN[(h // 12) % len(FAKE_GIVEN)]
        return f"{fake}{suffix}"

    s = PHONE_RE.sub(_mask_phone, text)
    s = EXT_RE.sub(_mask_ext, s)
    s = LANDLINE_RE.sub(_mask_landline, s)
    s = NAME_RECEIVER_RE.sub(_mask_name, s)
    return s
