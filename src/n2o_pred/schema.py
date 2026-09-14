"""The feature contract shared by preprocessing, training and inference."""

from dataclasses import asdict, dataclass

SCHEMA_VERSION = 2
UNKNOWN = 'unknown'
TARGET = 'Daily fluxes'
GROUP_COLUMNS = ('Publication', 'control_group')


@dataclass(frozen=True)
class FeatureSchema:
    numeric_static: tuple[str, ...] = ('Clay', 'BD', 'pH', 'SOC', 'C/N')
    numeric_dynamic: tuple[str, ...] = (
        'Temp',
        'Prec',
        'ST',
        'WFPS',
        'Split N amount',
        'ferdur',
        'Total N amount',
    )
    categorical_static: tuple[str, ...] = ('crop_class', 'rotation crop')
    categorical_dynamic: tuple[str, ...] = ('fertilization_class', 'appl_class')
    rnn_dynamic: tuple[str, ...] = ('Temp', 'Prec', 'ST', 'WFPS', 'Split N amount', 'ferdur')
    rf_dynamic: tuple[str, ...] = ('Temp', 'Prec', 'ST', 'WFPS', 'Total N amount')
    log_features: tuple[str, ...] = ('Prec', 'Split N amount', 'ferdur')

    def to_dict(self):
        return {key: list(value) for key, value in asdict(self).items()}

    @classmethod
    def from_dict(cls, value):
        return cls(**{key: tuple(items) for key, items in value.items()})


SCHEMA = FeatureSchema()

# Aliases express the existing broad crop classes; no extra vegetable seasons.
_CROP_ALIASES = {
    'winter wheat': 'wheat',
    'spring wheat': 'wheat',
    'summer maize': 'maize',
    'spring maize': 'maize',
    'corn': 'maize',
    'early rice': 'rice',
    'late rice': 'rice',
    'rice paddy': 'rice',
    'vegetable': 'vegetables',
    'vegetable rotation': 'vegetables',
    'summer fallow': 'fallow',
    'winter fallow': 'fallow',
    'rapeseed': 'oilplant',
    'oilseed rape': 'oilplant',
    'rape': 'oilplant',
    'soybean': 'legume',
    'summer soybean': 'legume',
    'green soybean': 'legume',
    'pea': 'legume',
    'milk vetch': 'legume',
    'sugar beet': 'sugarbeet',
    'none': 'none',
    'no previous crop': 'none',
}
for _vegetable in (
    'tomato',
    'lettuce',
    'chili pepper',
    'cabbage',
    'radish',
    'cucumber',
    'pepper',
    'chinese cabbage',
    'welsh onion',
    'purple caitai',
    'green vegetables',
    'celery',
    'pakchoi',
    'spinach',
    'chinese cabbage (continuous cropping for 3 years)',
):
    _CROP_ALIASES[_vegetable] = 'vegetables'


def normalize_crop(value, *, previous=False):
    """Normalize labels; ambiguous rotation descriptions are not previous crops."""
    import pandas as pd

    if pd.isna(value) or not str(value).strip():
        return UNKNOWN
    value = ' '.join(str(value).strip().lower().split())
    if value in {'nan', 'na', 'n/a', 'unknown', 'not reported'}:
        return UNKNOWN
    if value in _CROP_ALIASES:
        return _CROP_ALIASES[value]
    if previous and any(token in value for token in ('/', ';', ' or ', 'rotation')):
        return UNKNOWN
    return value
