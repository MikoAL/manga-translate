"""Core data structures for pages, detected text regions, and project sessions."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

RegionSource = Literal["bubble", "frameless", "manual"]
BackgroundKind = Literal["solid", "screentone", "translucent", "frameless", "skip"]
CleanMethod = Literal["fill", "lama", "procedural", "telea", "skip"]
Orientation = Literal["auto", "vertical", "horizontal"]


def default_clean_method(kind: BackgroundKind) -> CleanMethod:
    if kind == "solid":
        return "fill"
    if kind == "skip":
        return "skip"
    return "lama"


@dataclass
class Region:
    """A single speech bubble or frameless text region on a manga page."""

    id: int
    polygon: list[list[int]]
    source: RegionSource = "bubble"
    score: float = 1.0
    kind: BackgroundKind = "solid"
    clean_method: CleanMethod = "fill"
    bg_color: int = 255
    uniformity: float = 1.0
    screentone_score: float = 0.0
    ocr_text: str = ""
    ocr_issue: bool = False
    translation: str = ""
    orientation: Orientation = "auto"
    rendered_orientation: str = "vertical"
    font_size: int = 0
    typeset_failed: bool = False
    human_edited_polygon: bool = False
    human_edited_kind: bool = False
    human_edited_clean: bool = False
    human_edited_translation: bool = False
    human_edited_bg_color: bool = False
    procedural_params: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Region:
        known = {k: data[k] for k in cls.__dataclass_fields__ if k in data}
        return cls(**known)


@dataclass
class PageState:
    """Persistent state of one manga page across all pipeline stages."""

    page_id: str
    image_path: str
    width: int
    height: int
    regions: list[Region] = field(default_factory=list)
    frames: list[list[int]] = field(default_factory=list)
    page_summary: str = ""
    timings: dict[str, float] = field(default_factory=dict)
    human_edits: dict[str, int] = field(
        default_factory=lambda: {
            "polygon": 0,
            "kind": 0,
            "clean": 0,
            "translation": 0,
            "typeset": 0,
        }
    )

    def to_dict(self) -> dict[str, Any]:
        return {
            "page_id": self.page_id,
            "image_path": self.image_path,
            "width": self.width,
            "height": self.height,
            "regions": [r.to_dict() for r in self.regions],
            "frames": self.frames,
            "page_summary": self.page_summary,
            "timings": self.timings,
            "human_edits": self.human_edits,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PageState:
        regions = [Region.from_dict(r) for r in data.get("regions", [])]
        return cls(
            page_id=data["page_id"],
            image_path=data["image_path"],
            width=int(data["width"]),
            height=int(data["height"]),
            regions=regions,
            frames=data.get("frames", []),
            page_summary=data.get("page_summary", ""),
            timings=data.get("timings", {}),
            human_edits=data.get(
                "human_edits",
                {"polygon": 0, "kind": 0, "clean": 0, "translation": 0, "typeset": 0},
            ),
        )


@dataclass
class ProjectState:
    """Multi-page translation project saved on disk for CLI and Web UI."""

    name: str
    story_summary: str = ""
    pages: list[PageState] = field(default_factory=list)
    config: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "story_summary": self.story_summary,
            "pages": [p.to_dict() for p in self.pages],
            "config": self.config,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ProjectState:
        return cls(
            name=data.get("name", "manga-project"),
            story_summary=data.get("story_summary", ""),
            pages=[PageState.from_dict(p) for p in data.get("pages", [])],
            config=data.get("config", {}),
        )

    def get_page(self, page_id: str) -> PageState | None:
        for page in self.pages:
            if page.page_id == page_id:
                return page
        return None
