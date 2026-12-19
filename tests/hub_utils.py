"""Offline path filtering for upstream's mocked Hugging Face repository tests."""
from fnmatch import fnmatchcase


def filter_repo_objects(paths, *, allow_patterns, ignore_patterns):
    for path in paths:
        if any(fnmatchcase(path, pattern) for pattern in allow_patterns) and not any(
            fnmatchcase(path, pattern) for pattern in ignore_patterns
        ):
            yield path
