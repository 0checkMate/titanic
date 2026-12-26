"""Feature engineering for the Kaggle Titanic project.

The logic is split by what each step is allowed to learn from:

* fit_params(train_raw)   statistics learned from the training frame only
                          (Age medians, Fare medians by class, Embarked fill).
* count_tickets(*frames)  ticket counts over train + test together. Label-free,
                          so it is leak-free, but it is transductive by design.
* build_features(...)     row-wise logic applied identically to both frames, so
                          train and test cannot be processed differently.
"""
from pathlib import Path

import numpy as np
import pandas as pd

TARGET, IDENT = 'Survived', 'PassengerId'

CORE_NUM = ['Age']
CORE_CAT = ['Sex', 'Pclass', 'Title', 'Embarked']
CAND_NUM = ['TicketGroupSize', 'FamilySize', 'LogFare', 'LogFarePerPerson']
CAND_CAT = ['DeckGroup', 'FamilyBand', 'TicketBand']
CAND_BIN = ['AgeMissing', 'HasCabin', 'IsAlone']
FEATURES = CORE_NUM + CORE_CAT + CAND_NUM + CAND_CAT + CAND_BIN

TITLE_MAP = {
    'Mr': 'Mr', 'Mrs': 'Mrs', 'Miss': 'Miss', 'Master': 'Master',
    'Ms': 'Miss', 'Mlle': 'Miss', 'Mme': 'Mrs',
}
DECK_MAP = {'B': 'B', 'C': 'C', 'D': 'D', 'E': 'E', 'U': 'U'}


def _group_title(name):
    title = name.split(',')[1].split('.')[0].strip()
    return TITLE_MAP.get(title, 'Rare')


def _family_band(size):
    if size == 1:
        return 'Alone'
    if size <= 4:
        return 'Small'
    if size <= 6:
        return 'Medium'
    return 'Large'


def _ticket_band(size):
    if size == 1:
        return 'Solo'
    if size <= 4:
        return 'Group'
    return 'Large'


def fit_params(train_raw):
    """Learn every train-only statistic once; the result is applied to both frames."""
    train = train_raw.copy()
    train['Title'] = train['Name'].apply(_group_title)
    return {
        'age_by_title_class': train.groupby(['Title', 'Pclass'])['Age'].median(),
        'age_by_title': train.groupby('Title')['Age'].median(),
        'age_global': train['Age'].median(),
        'fare_by_class': train.groupby('Pclass')['Fare'].median(),
        'embarked_fill': train['Embarked'].mode().iloc[0],
    }


def count_tickets(*frames):
    """Passengers per ticket across all frames given (uses no labels)."""
    return pd.concat([f['Ticket'] for f in frames]).value_counts()


def build_features(raw, params, ticket_counts):
    """Return a copy of `raw` with every engineered column added."""
    df = raw.copy()

    # Title, then the missing-Age flag BEFORE Age is filled
    df['Title'] = df['Name'].apply(_group_title)
    df['AgeMissing'] = df['Age'].isna().astype(int)

    # Age: Title+Pclass median, then Title median, then global median
    by_pair = df.apply(
        lambda r: params['age_by_title_class'].get((r['Title'], r['Pclass'])), axis=1
    ).astype(float)
    by_title = df['Title'].map(params['age_by_title'])
    df['Age'] = df['Age'].fillna(by_pair).fillna(by_title).fillna(params['age_global'])

    # Fare by class, Embarked mode (both from train)
    df['Fare'] = df['Fare'].fillna(df['Pclass'].map(params['fare_by_class']))
    df['Embarked'] = df['Embarked'].fillna(params['embarked_fill'])

    # Cabin
    df['HasCabin'] = df['Cabin'].notna().astype(int)
    df['Deck'] = df['Cabin'].str[0].fillna('U')
    df['DeckGroup'] = df['Deck'].map(DECK_MAP).fillna('Other')

    # Family
    df['FamilySize'] = df['SibSp'] + df['Parch'] + 1
    df['IsAlone'] = (df['FamilySize'] == 1).astype(int)
    df['FamilyBand'] = df['FamilySize'].apply(_family_band)

    # Ticket group
    df['TicketGroupSize'] = df['Ticket'].map(ticket_counts)
    df['TicketBand'] = df['TicketGroupSize'].apply(_ticket_band)

    # Fare transforms
    df['FarePerPerson'] = df['Fare'] / df['TicketGroupSize']
    df['LogFare'] = np.log1p(df['Fare'])
    df['LogFarePerPerson'] = np.log1p(df['FarePerPerson'])
    return df


def check_features(df):
    """Contract for modelling: every feature present, none missing."""
    missing = [c for c in FEATURES if c not in df.columns]
    assert not missing, f'Missing feature columns: {missing}'
    nan_cols = df[FEATURES].isna().sum()
    assert nan_cols.sum() == 0, f'NaN in: {nan_cols[nan_cols > 0].to_dict()}'


def make_datasets(data_dir='../data'):
    """Raw CSVs in, model-ready train and test frames out."""
    data_dir = Path(data_dir)
    train_raw = pd.read_csv(data_dir / 'train.csv')
    test_raw = pd.read_csv(data_dir / 'test.csv')

    params = fit_params(train_raw)
    counts = count_tickets(train_raw, test_raw)
    train = build_features(train_raw, params, counts)
    test = build_features(test_raw, params, counts)

    check_features(train)
    check_features(test)
    return train, test