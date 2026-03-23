"""Natural-language query parser service."""

from __future__ import annotations

import re

from app.schemas.search import ParsedQuerySchema


def _unique(values: list[str]) -> list[str]:
    seen: set[str] = set()
    output: list[str] = []
    for value in values:
        if value and value not in seen:
            seen.add(value)
            output.append(value)
    return output


class QueryParserService:
    """Convert free-form Chinese prompts into stable structured search fields."""

    SCENE_RULES = [
        ("审讯", "interrogation hall"),
        ("王座", "throne room"),
        ("宫廷", "royal court"),
        ("大厅", "great hall"),
        ("牢房", "dungeon"),
        ("战场", "battlefield"),
        ("森林", "forest path"),
    ]
    LIGHTING_RULES = [
        ("火把", "warm torchlight"),
        ("烛光", "candlelight"),
        ("逆光", "backlight"),
        ("夜", "low-key night"),
        ("昏暗", "dim low-key lighting"),
    ]
    MOOD_RULES = [
        ("压迫", "oppressive"),
        ("紧张", "tense"),
        ("审慎", "restrained"),
        ("阴森", "dark"),
        ("肃穆", "solemn"),
        ("宏大", "epic"),
    ]
    CAMERA_RULES = [
        ("大全景", "wide shot"),
        ("全景", "wide shot"),
        ("中景", "medium shot"),
        ("近景", "medium close-up"),
        ("特写", "close-up"),
        ("低机位", "low angle"),
        ("高机位", "high angle"),
        ("俯拍", "top-down"),
        ("仰拍", "upward angle"),
    ]
    PROP_RULES = [
        ("火把", "torch"),
        ("石墙", "stone wall"),
        ("石柱", "stone pillar"),
        ("王座", "throne"),
        ("桌", "table"),
        ("横幅", "banner"),
        ("锁链", "chain"),
        ("盔甲", "armor"),
    ]
    SUBJECT_RULES = [
        ("女人", "woman"),
        ("女性", "woman"),
        ("女主", "woman"),
        ("女孩", "young woman"),
        ("少女", "young woman"),
        ("男人", "man"),
        ("男性", "man"),
        ("男主", "man"),
        ("老人", "elderly person"),
        ("孩子", "child"),
        ("小孩", "child"),
        ("群像", "group of people"),
        ("众人", "group of people"),
    ]
    KEYWORD_TRANSLATIONS = {
        "中世纪": "medieval",
        "石头大厅": "stone hall",
        "石厅": "stone hall",
        "大厅": "great hall",
        "火把": "torch",
        "火把照明": "torch-lit",
        "压迫感": "oppressive",
        "审讯戏": "interrogation scene",
        "审讯": "interrogation",
        "中景": "medium shot",
        "低机位": "low angle",
        "高机位": "high angle",
        "女人": "woman",
        "女性": "woman",
        "男人": "man",
        "宫廷": "royal court",
        "王座": "throne room",
        "牢房": "dungeon",
        "昏暗": "dark lighting",
        "夜戏": "night scene",
    }

    def parse(self, raw_query: str) -> ParsedQuerySchema:
        """Parse a raw search query into a stable structured schema."""

        normalized_query = re.sub(r"\s+", " ", raw_query.strip())
        text = normalized_query.lower()
        keywords = _unique(
            [token for token in re.split(r"[，,。；;、\s]+", normalized_query) if token]
        )

        genre = self._infer_genre(text)
        scene_type = self._match_first(text, self.SCENE_RULES)
        lighting = self._match_first(text, self.LIGHTING_RULES)
        mood = self._match_many(text, self.MOOD_RULES)
        camera = self._match_many(text, self.CAMERA_RULES)
        props = self._match_many(text, self.PROP_RULES)
        subjects = self._match_many(text, self.SUBJECT_RULES)
        time_period = (
            "medieval"
            if any(keyword in text for keyword in ("中世纪", "王国", "宫廷", "骑士"))
            else None
        )
        translated_keywords = self._translate_keywords(keywords)

        return ParsedQuerySchema(
            raw_query=raw_query,
            normalized_query=normalized_query,
            genre=genre,
            scene_type=scene_type,
            lighting=lighting,
            time_period=time_period,
            mood=mood,
            camera=camera,
            props=props,
            subjects=subjects,
            keywords=keywords,
            translated_keywords=translated_keywords,
        )

    def build_embedding_text(self, parsed_query: ParsedQuerySchema) -> str:
        """Build a retrieval-friendly text string from parsed attributes."""

        parts = []
        for value in (
            parsed_query.genre,
            parsed_query.scene_type,
            parsed_query.lighting,
            parsed_query.time_period,
        ):
            if value:
                parts.append(value)
        parts.extend(parsed_query.mood)
        parts.extend(parsed_query.camera)
        parts.extend(parsed_query.props)
        parts.extend(parsed_query.subjects)
        parts.extend(parsed_query.translated_keywords)
        parts.append(parsed_query.normalized_query)
        return ", ".join(_unique(parts))

    def _infer_genre(self, text: str) -> str | None:
        medieval = any(
            keyword in text for keyword in ("中世纪", "王国", "宫廷", "石头大厅", "骑士")
        )
        political = any(keyword in text for keyword in ("审讯", "权谋", "宫廷", "王座"))
        fantasy = any(keyword in text for keyword in ("魔法", "龙", "奇幻"))
        war = any(keyword in text for keyword in ("战场", "军队", "盔甲"))

        if medieval and political:
            return "medieval political drama"
        if medieval and fantasy:
            return "medieval fantasy drama"
        if medieval and war:
            return "medieval war drama"
        if political:
            return "political drama"
        if fantasy:
            return "fantasy drama"
        return None

    @staticmethod
    def _match_first(text: str, rules: list[tuple[str, str]]) -> str | None:
        for keyword, normalized in rules:
            if keyword in text:
                return normalized
        return None

    @staticmethod
    def _match_many(text: str, rules: list[tuple[str, str]]) -> list[str]:
        return _unique([normalized for keyword, normalized in rules if keyword in text])

    def _translate_keywords(self, keywords: list[str]) -> list[str]:
        translated: list[str] = []
        for keyword in keywords:
            mapped = self.KEYWORD_TRANSLATIONS.get(keyword)
            if mapped:
                translated.append(mapped)
                continue
            for source, target in self.KEYWORD_TRANSLATIONS.items():
                if source in keyword:
                    translated.append(target)
                    break
        return _unique(translated)
