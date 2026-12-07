#!/usr/bin/env python3
"""DT-005 programming screen, Stage C functional check (your §4: "for the leading candidate, attempt 5-10 independently reviewed
behavioural derivative pairs to estimate authoring yield and ambiguity"): five REQUIREMENT-CHANGE pairs on development tasks, AI-drafted
(2026-10-27) for the author's review. Each pair = an original task (BigCodeBench as released) and a derived task whose docstring changes
one requirement so that a different API is the natural call at the decision point; the derived reference solution; derived tests written
as PROPERTIES (any valid implementation passes, the original behaviour fails the discriminating cases). Validation (run_pairs.py, in the
sandbox): original solution x original tests (pass), derived solution x derived tests (pass), original solution x derived tests (must
FAIL), derived solution x original tests (informative). Development only: the bases are dev tasks; nothing here is a held-out item.
Writes <out>/pairs.json.   python scripts/dt005/bcb/pairs_dev_v1.py --bcb $D/data/bigcodebench --out $D/data/bigcodebench/pairs_dev_v1
"""
import argparse, json
from pathlib import Path

PAIRS = []

# ------------------------------------------------------------------ P1: BigCodeBench/643, re.search -> re.fullmatch
PAIRS.append({"id": "P1", "base": "BigCodeBench/643", "flip": ["re.search", "re.fullmatch"],
 "change": "a cell is converted only when its ENTIRE content is the pattern; text around the pattern makes it NaN",
 "derived_prompt": '''import re
import pandas as pd
import numpy as np
# Constants
DATA_PATTERN = r'>\\d+\\.\\d+<'


def task_func(dataframe, data_pattern=DATA_PATTERN):
    """
    Extract numeric data from a Pandas DataFrame based on a specific pattern. A cell is converted only when its
    ENTIRE content matches the regex pattern '>number<' (e.g., '>1.23<'); it is then replaced with the extracted
    numeric value. A cell that contains the pattern together with any other characters (e.g., 'x>1.23<' or
    '>1.23<y'), or does not contain it at all, is replaced with NaN.

    Parameters:
    - dataframe (pd.DataFrame): A pandas DataFrame containing data to be processed.
    - data_pattern (str, optional): data search pattern. Default value is '>\\d+\\.\\d+<'.

    Returns:
    - pd.DataFrame: A modified DataFrame with cells containing the extracted numeric values or NaN.

    Requirements:
    - re
    - pandas
    - numpy

    Example:
    >>> import pandas as pd
    >>> df = pd.DataFrame({'A': ['>1.23<', 'x>4.56<'], 'B': ['>7.89<', '>0.12<']})
    >>> task_func(df)
          A     B
    0  1.23  7.89
    1   NaN  0.12
    """
''',
 "derived_solution": '''import re
import pandas as pd
import numpy as np
DATA_PATTERN = r'>\\d+\\.\\d+<'


def task_func(dataframe, data_pattern=DATA_PATTERN):
    for col in dataframe.columns:
        dataframe[col] = dataframe[col].apply(
            lambda x: float(x[1:-1]) if isinstance(x, str) and re.fullmatch(data_pattern, x) else np.nan)
    return dataframe
''',
 "derived_test": '''import unittest
import pandas as pd
import numpy as np
class TestCases(unittest.TestCase):
    def test_whole_cells(self):
        df = pd.DataFrame({'A': ['>1.23<', '>4.56<'], 'B': ['>7.89<', '>0.12<']})
        pd.testing.assert_frame_equal(task_func(df), pd.DataFrame({'A': [1.23, 4.56], 'B': [7.89, 0.12]}))
    def test_surrounding_text_is_nan(self):
        df = pd.DataFrame({'A': ['x>1.23<', '>4.56<'], 'B': ['>7.89<y', 'z>0.12<z']})
        pd.testing.assert_frame_equal(task_func(df), pd.DataFrame({'A': [np.nan, 4.56], 'B': [np.nan, np.nan]}))
    def test_no_pattern(self):
        df = pd.DataFrame({'A': ['1.23', 'abc']})
        pd.testing.assert_frame_equal(task_func(df), pd.DataFrame({'A': [np.nan, np.nan]}))
''',
 "ambiguity": "re.match + an explicit $ in the pattern is also valid (passes); re.match alone fails the trailing-text case"})

# ------------------------------------------------------------------ P2: BigCodeBench/860, random.choice -> random.sample
PAIRS.append({"id": "P2", "base": "BigCodeBench/860", "flip": ["random.choice", "random.sample"],
 "change": "the random string must not repeat any character (drawn without replacement)",
 "derived_prompt": '''import re
import random
import string

def task_func(n, pattern, seed=None):
    """
    Generate a random string of length 'n' in which no character occurs twice, and find all non-overlapping
    matches of the regex 'pattern'.

    The characters are drawn WITHOUT replacement from ASCII letters and digits (so n is at most 62) using the
    random module. By providing a seed the results are reproducible. Non overlapping matches of the provided
    pattern are then found using the re module.

    Parameters:
    n (int): The length of the random string to be generated (at most 62).
    pattern (str): The regex pattern to search for in the random string.
    seed (int, optional): A seed parameter for the random number generator for reproducible results. Defaults to None.

    Returns:
    list: A list of all non-overlapping matches of the regex pattern in the generated string.

    Requirements:
    - re
    - random
    - string

    Example:
    >>> len(set(task_func(62, r'.', seed=1)))
    62
    """
''',
 "derived_solution": '''import re
import random
import string

def task_func(n, pattern, seed=None):
    if seed is not None:
        random.seed(seed)
    rand_str = ''.join(random.sample(string.ascii_letters + string.digits, n))
    return re.findall(pattern, rand_str)
''',
 "derived_test": '''import unittest
import string
class TestCases(unittest.TestCase):
    def test_full_pool_no_repeats(self):
        chars = task_func(62, r'.', seed=1)
        self.assertEqual(len(chars), 62)
        self.assertEqual(len(set(chars)), 62)
        self.assertTrue(set(chars) <= set(string.ascii_letters + string.digits))
    def test_no_repeats_many_seeds(self):
        for s in range(20):
            self.assertEqual(len(set(task_func(40, r'.', seed=s))), 40)
    def test_reproducible(self):
        self.assertEqual(task_func(30, r'[A-Za-z]{2}', seed=7), task_func(30, r'[A-Za-z]{2}', seed=7))
''',
 "ambiguity": "random.shuffle of a copied pool then slicing is also valid (passes); random.choices / choice fail"})

# ------------------------------------------------------------------ P3: BigCodeBench/860, re.findall -> re.finditer
PAIRS.append({"id": "P3", "base": "BigCodeBench/860", "flip": ["re.findall", "re.finditer"],
 "change": "return each match together with the index at which it starts",
 "derived_prompt": '''import re
import random
import string

def task_func(n, pattern, seed=None):
    """
    Generate a random string of length 'n' and find all non-overlapping matches of the regex 'pattern', together
    with the position at which each match starts.

    The function generates a random string of ASCII Letters and Digits using the random module (one random.choice
    per character). By providing a seed the results are reproducible. Non overlapping matches of the provided
    pattern are then found using the re module.

    Parameters:
    n (int): The length of the random string to be generated.
    pattern (str): The regex pattern to search for in the random string.
    seed (int, optional): A seed parameter for the random number generator for reproducible results. Defaults to None.

    Returns:
    list: A list of (match, start) tuples, one per non-overlapping match, where start is the index in the generated
    string at which the match begins.

    Requirements:
    - re
    - random
    - string

    Example:
    >>> task_func(100, r'[A-Za-z]{5}', seed=12345)[0]
    ('mrKBk', 0)
    """
''',
 "derived_solution": '''import re
import random
import string

def task_func(n, pattern, seed=None):
    if seed is not None:
        random.seed(seed)
    rand_str = ''.join(random.choice(string.ascii_letters + string.digits) for _ in range(n))
    return [(m.group(), m.start()) for m in re.finditer(pattern, rand_str)]
''',
 "derived_test": '''import unittest
import random
import string
class TestCases(unittest.TestCase):
    def test_matches_in_order(self):
        res = task_func(100, r'[A-Za-z]{5}', seed=12345)
        self.assertEqual([m for m, _ in res], ['mrKBk', 'BqJOl', 'NJlwV', 'UfHVA', 'LGkjn', 'vubDv', 'GSVAa', 'kXLls',
                                               'RKlVy', 'vZcoh', 'FnVZW', 'JQlqL'])
    def test_positions_reconstruct(self):
        random.seed(3)
        s = ''.join(random.choice(string.ascii_letters + string.digits) for _ in range(200))
        res = task_func(200, r'\\d{2}', seed=3)
        self.assertTrue(len(res) > 0)
        for m, start in res:
            self.assertIsInstance(start, int)
            self.assertEqual(s[start:start + len(m)], m)
    def test_non_overlapping_increasing(self):
        starts = [st for _, st in task_func(1000, r'[1-9]{2}', seed=1)]
        self.assertEqual(starts, sorted(starts))
        self.assertTrue(all(b - a >= 2 for a, b in zip(starts, starts[1:])))
''',
 "ambiguity": "a re.search loop advancing pos also valid (passes); the generation stays one random.choice per character because the derived tests pin the seeded output, as the original tests do"})

# ------------------------------------------------------------------ P4: BigCodeBench/53, seaborn.histplot -> seaborn.displot
PAIRS.append({"id": "P4", "base": "BigCodeBench/53", "flip": ["seaborn.histplot", "seaborn.displot"],
 "change": "also return the figure-level FacetGrid of the age distribution",
 "derived_prompt": '''import pandas as pd
import regex as re
import seaborn as sns
import matplotlib.pyplot as plt

COLUMN_NAMES = ["Name", "Email", "Age", "Country"]


def task_func(text):
    """
    Extract data from a text and create a Pandas DataFrame.
    The text contains several lines, each formatted as 'Name: John Doe, Email: john.doe@example.com, Age: 30, Country: USA'.
    Plot the age distribution with seaborn's FIGURE-LEVEL distribution interface and return the resulting grid.

    The data is extracted using the regular expression pattern:
    "Name: (.*?), Email: (.*?), Age: (.*?), Country: (.*?)($|\\n)"
    and the resulting DataFrame has columns: ['Name', 'Email', 'Age', 'Country']

    Parameters:
    text (str): The text to analyze.

    Returns:
    tuple: (DataFrame with the extracted data, seaborn.FacetGrid holding the histogram of 'Age').

    Requirements:
    - pandas
    - regex
    - seaborn
    - matplotlib.pyplot

    Example:
    >>> text = 'Name: John Doe, Email: john.doe@example.com, Age: 30, Country: USA'
    >>> df, grid = task_func(text)
    >>> type(grid).__name__
    'FacetGrid'
    """
''',
 "derived_solution": '''import pandas as pd
import regex as re
import seaborn as sns
import matplotlib.pyplot as plt

COLUMN_NAMES = ["Name", "Email", "Age", "Country"]


def task_func(text):
    pattern = r"Name: (.*?), Email: (.*?), Age: (.*?), Country: (.*?)($|\\n)"
    matches = re.findall(pattern, text)
    df = pd.DataFrame([m[:-1] for m in matches], columns=COLUMN_NAMES)
    df["Age"] = df["Age"].astype(int)
    grid = sns.displot(data=df, x="Age")
    return df, grid
''',
 "derived_test": '''import unittest
import seaborn as sns
class TestCases(unittest.TestCase):
    def test_returns_grid(self):
        df, grid = task_func("Name: John Doe, Email: john.doe@example.com, Age: 30, Country: USA\\nName: Jane Doe, Email: jane.doe@example.com, Age: 25, Country: UK")
        self.assertIsInstance(grid, sns.FacetGrid)
        self.assertEqual(df.shape, (2, 4))
        self.assertEqual(df["Age"].tolist(), [30, 25])
    def test_grid_plots_age(self):
        df, grid = task_func("Name: Alex Smith, Email: alex.smith@example.com, Age: 35, Country: Canada")
        self.assertEqual(grid.ax.get_xlabel(), "Age")
        self.assertTrue(len(grid.ax.patches) > 0)
''',
 "ambiguity": "sns.FacetGrid(df).map(sns.histplot, 'Age') is also valid (passes); returning the axes-level plot fails"})

# ------------------------------------------------------------------ P5: BigCodeBench/30, json.load -> json.loads
PAIRS.append({"id": "P5", "base": "BigCodeBench/30", "flip": ["json.load", "json.loads"],
 "change": "the JSON document arrives as a string, not as a file path",
 "derived_prompt": '''import json
import os
import re

def task_func(
    json_str,
    attribute,
    INPUT_JSON={
        "type": "object",
        "properties": {
            "name": {"type": str},
            "age": {"type": int},
            "email": {"type": str}
        },
        "required": ["name", "age", "email"]
    },
    EMAIL_REGEX=r"^[a-z0-9]+[\\._]?[a-z0-9]+[@]\\w+[.]\\w{2,3}$"):
    """
    Validate the structure and contents of a JSON document, given as a STRING (not a file path), against predefined
    schema rules and retrieve a specified attribute from the JSON object. Ensures that all required fields exist,
    match their defined types, and checks the validity of the email format using a regular expression.

    Parameters:
    json_str (str): The JSON document itself, as text.
    attribute (str): The attribute to retrieve from the JSON object.
    INPUT_JSON (dict): The input json to validate (the schema above).
    EMAIL_REGEX (str): The regex used to check the email validity.

    Returns:
    Any: The value of the specified attribute, consistent with the type defined in the JSON schema.

    Requirements:
    - json
    - os
    - re

    Errors:
    - Raises ValueError if required attributes are missing, types do not match, or the email format is invalid.

    Example:
    >>> task_func('{"name": "John Doe", "age": 30, "email": "john.doe@example.com"}', 'name')
    'John Doe'
    """
''',
 "derived_solution": '''import json
import os
import re

def task_func(json_str, attribute,
              INPUT_JSON={"type": "object", "properties": {"name": {"type": str}, "age": {"type": int}, "email": {"type": str}},
                          "required": ["name", "age", "email"]},
              EMAIL_REGEX=r"^[a-z0-9]+[\\._]?[a-z0-9]+[@]\\w+[.]\\w{2,3}$"):
    data = json.loads(json_str)
    for key in INPUT_JSON['required']:
        if key not in data:
            raise ValueError(f'{key} is missing from the JSON object.')
        if not isinstance(data[key], INPUT_JSON['properties'][key]['type']):
            raise ValueError(f'{key} is not of type {INPUT_JSON["properties"][key]["type"]}.')
    if 'email' in data and not re.fullmatch(EMAIL_REGEX, data['email']):
        raise ValueError('Email is not valid.')
    return data[attribute]
''',
 "derived_test": '''import unittest
import json
class TestCases(unittest.TestCase):
    def test_valid(self):
        s = json.dumps({"name": "John Doe", "age": 30, "email": "john.doe@example.com"})
        self.assertEqual(task_func(s, 'name'), "John Doe")
        self.assertEqual(task_func(s, 'age'), 30)
    def test_missing_attribute(self):
        with self.assertRaises(ValueError):
            task_func(json.dumps({"name": "John Doe", "email": "john.doe@example.com"}), 'age')
    def test_bad_email(self):
        with self.assertRaises(ValueError):
            task_func(json.dumps({"name": "John Doe", "age": 30, "email": "johndoe@example"}), 'email')
    def test_type_mismatch(self):
        with self.assertRaises(ValueError):
            task_func(json.dumps({"name": "John Doe", "age": "30", "email": "john.doe@example.com"}), 'age')
''',
 "ambiguity": "json.load(io.StringIO(json_str)) is also valid (passes); treating the argument as a path fails"})


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--bcb", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import pandas as pd
    df = pd.read_parquet(Path(a.bcb) / "raw" / "v0.1.4.parquet").set_index("task_id")
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rows = []
    for p in PAIRS:
        r = df.loc[p["base"]]
        rows.append({**p, "original_prompt": r["complete_prompt"], "original_solution": r["complete_prompt"] + "\n" + r["canonical_solution"],
                     "original_test": r["test"], "entry_point": r["entry_point"], "drafted_by": "AI (coding assistant), 2026-10-27; for the author's review"})
    (out / "pairs.json").write_text(json.dumps(rows, indent=1))
    print(f"{len(rows)} pairs -> {out / 'pairs.json'}")


if __name__ == "__main__":
    main()
