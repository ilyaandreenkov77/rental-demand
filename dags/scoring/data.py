import re

import pandas as pd


def sql_name(value):
    parts = value.split('.')
    if any(re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*', part) is None for part in parts):
        raise ValueError(f'Некорректный SQL-идентификатор: {value}')
    return '.'.join(f'"{part}"' for part in parts)


def read_query(connection, query, params=None):
    with connection.cursor() as cursor:
        cursor.execute(query, params)
        return pd.DataFrame(cursor.fetchall(), columns=[col[0] for col in cursor.description])

