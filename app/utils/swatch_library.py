from dataclasses import dataclass
from pathlib import Path

SAMPLE_DIR = Path(__file__).resolve().parents[2] / "static" / "sample_fabrics"


@dataclass(frozen=True)
class PresetSwatch:
    slug: str
    name: str
    hint: str

    @property
    def path(self) -> Path:
        return SAMPLE_DIR / f"{self.slug}.jpg"


PRESETS: tuple[PresetSwatch, ...] = (
    PresetSwatch("royal_blue_velvet", "Royal Blue Velvet", "Royal blue velvet, heavy weight, plush pile"),
    PresetSwatch("gold_zari_organza", "Gold Zari Organza", "Gold zari organza, sheer and crisp"),
    PresetSwatch("maroon_banarasi_silk", "Maroon Banarasi Silk", "Maroon Banarasi silk with gold buti and zari border"),
    PresetSwatch("bottle_green_katan_silk", "Bottle Green Katan Silk", "Bottle green Katan silk, medium weight with sheen and gold border"),
    PresetSwatch("blush_pink_georgette", "Blush Pink Georgette", "Blush pink georgette, lightweight and fluid"),
    PresetSwatch("ivory_chikankari_cotton", "Ivory Chikankari Cotton", "Ivory cotton with white chikankari embroidery, breathable"),
    PresetSwatch("mustard_bandhani", "Mustard Bandhani", "Mustard bandhani cotton silk with red tie-dye dots"),
    PresetSwatch("indigo_block_print", "Indigo Block Print Cotton", "Indigo hand block-printed cotton, medium weight"),
    PresetSwatch("peach_net_zari", "Peach Net with Zari", "Peach soft net with scattered zari work, sheer"),
    PresetSwatch("black_sequin_chiffon", "Black Sequin Chiffon", "Black chiffon with silver sequins, lightweight and flowing"),
)

DEMO_COMBOS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Velvet + Organza", ("royal_blue_velvet", "gold_zari_organza")),
    ("Banarasi + Georgette", ("maroon_banarasi_silk", "blush_pink_georgette")),
    ("Bandhani + Block Print + Chikankari", ("mustard_bandhani", "indigo_block_print", "ivory_chikankari_cotton")),
)

PRESETS_BY_SLUG = {preset.slug: preset for preset in PRESETS}
