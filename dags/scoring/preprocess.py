import pandas as pd


KEY = ['city', 'listing_id']
CAT_COLS = ['city', 'room_type', 'property_type', 'instant_bookable']
NUM_COLS = [
    'accommodates', 'bedrooms', 'beds', 'bathrooms',
    'minimum_nights', 'description_length',
]
FEATURES = CAT_COLS + NUM_COLS
CITY_ALIASES = {
    'los angeles': 'la',
    'new york': 'nyc',
    'new york city': 'nyc',
    'münchen': 'munich',
    'wien': 'vienna',
}


def normalize_listings(raw):
    df = raw.copy()
    if 'listing_id' not in df.columns and 'id' in df.columns:
        df = df.rename(columns={'id': 'listing_id'})
    if not set(KEY).issubset(df.columns):
        raise ValueError('В срезе нужны city и listing_id (или id)')
    df['city'] = df['city'].astype('string').str.strip().str.lower().replace(CITY_ALIASES)
    df['listing_id'] = df['listing_id'].astype('string').str.strip()
    if df[KEY].isna().any().any() or df[KEY].eq('').any().any():
        raise ValueError('Пустой город или идентификатор объявления')
    return df


def add_capacity_features(df):
    beds = pd.to_numeric(df['beds'], errors='coerce')
    accommodates = pd.to_numeric(df['accommodates'], errors='coerce')
    return df.assign(guests_per_bed=accommodates.div(beds.where(beds > 0)))


def make_features(df, features, categorical):
    if (
        len(features) != len(set(features))
        or set(features) not in (
            set(FEATURES),
            set(FEATURES) - {'description_length'},
            set(FEATURES) - {'city', 'description_length'},
            (set(FEATURES) - {'city', 'description_length'}) | {'guests_per_bed'},
        )
        or categorical != [col for col in features if col in CAT_COLS]
    ):
        raise ValueError('Конфигурация признаков не совпадает с тетрадкой обучения')

    df = df.copy()
    if 'description_length' in features and 'description_length' not in df.columns:
        if 'description' not in df.columns:
            raise ValueError('Для генерации description_length нужна колонка description')
        df['description_length'] = df['description'].astype('string').str.len()

    if 'guests_per_bed' in features and {'beds', 'accommodates'}.issubset(df.columns):
        df = add_capacity_features(df)

    missing = sorted(set(features) - set(df.columns))
    if missing:
        raise ValueError(f'В срезе нет признаков: {missing}')

    df = df[features].copy()
    for col in features:
        if col in categorical:
            df[col] = df[col].astype('string').fillna('unknown').astype(str)
        else:
            df[col] = pd.to_numeric(df[col], errors='coerce').astype(float)
    if 'description_length' in df:
        df['description_length'] = df['description_length'].fillna(0)
    return df
