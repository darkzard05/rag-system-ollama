"""Reference-region transitions for chunk metadata.

Opening and closing a bibliography used to be separate branches inside
``_postprocess_metadata``. Their title rules drifted (``1cbcd54`` and
``5052336``), so this state machine is the only owner of region transitions.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from common.constants import is_reference_section

_HEADING_RE = re.compile(r"^\s*#{1,6}\s+([^\n]+)")


@dataclass
class ReferenceRegion:
    """Track whether successive chunks belong to a reference section.

    A reference title opens the region for the current chunk. On later chunks,
    another reference title keeps it open, while a different Markdown heading
    or changed section metadata closes it. Continuation chunks without a new
    heading retain the current state.
    """

    active: bool = False
    previous_section: str = ""

    def update(self, content: str, section: str) -> bool:
        """Consume one chunk and return its reference-region membership."""
        content_lower = content.lower()
        section_lower = section.lower()
        first_line = content_lower.split("\n", 1)[0].strip().lstrip("#").strip()
        is_ref_marker = is_reference_section(first_line) or is_reference_section(
            section_lower
        )

        if not self.active and is_ref_marker:
            self.active = True
        elif self.active:
            heading = _HEADING_RE.match(content)
            heading_text = heading.group(1).lower() if heading else ""
            new_section = bool(heading_text) and not is_reference_section(heading_text)
            section_changed = (
                bool(section_lower)
                and section_lower != self.previous_section
                and not is_reference_section(section_lower)
            )
            if new_section or section_changed:
                self.active = False

        self.previous_section = section_lower
        return self.active
