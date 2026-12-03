"""根据固定 Diff 和管理员规则选择审查指导。"""

from fnmatch import fnmatchcase

from reviewguard.config.extensions import Skill, Source


def applies(source: Source, paths: tuple[str, ...]) -> bool:
    """按仓库相对路径的大小写敏感 glob 匹配。"""
    return any(fnmatchcase(path, pattern) for pattern in source.paths for path in paths)


def select_skills(
    skills: list[Skill], paths: tuple[str, ...], rules: list[str]
) -> tuple[Skill, ...]:
    """规则及语言条件均满足时按名称排序，避免清单顺序影响优先级。"""
    return tuple(
        skill
        for skill in sorted(skills, key=lambda entry: entry.name)
        if applies(skill, paths)
        and (not skill.rules or not set(skill.rules).isdisjoint(rules))
    )
