"""Resolve swimmer identities across older and newer HY3 registration IDs."""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path

from hytek_parser import parse_hy3


def normalized_name(value: str) -> str:
    return " ".join((value or "").split()).casefold()


def profile_key(first: str, last: str, birth_date, gender: str) -> tuple[str, str, str, str] | None:
    first, last = normalized_name(first), normalized_name(last)
    birthday = birth_date.isoformat() if hasattr(birth_date, "isoformat") else str(birth_date or "")[:10]
    gender = str(getattr(gender, "value", gender)).upper()
    if not first or not last or not birthday or gender not in {"M", "F"}:
        return None
    return first, last, birthday, gender


def swimmer_profile(swimmer) -> tuple[str, str, str, str] | None:
    return profile_key(swimmer.first_name, swimmer.last_name, swimmer.date_of_birth, swimmer.gender)


def original_pseudonym(swimmer) -> str:
    source_id = (swimmer.usa_swimming_id or "").strip()
    if not source_id:
        source_id = "|".join([
            normalized_name(swimmer.first_name), normalized_name(swimmer.last_name),
            swimmer.date_of_birth.isoformat() if swimmer.date_of_birth else "",
            (swimmer.team_code or "").strip().upper(),
        ])
    digest = hashlib.sha256(("illinois-championships-v1\0" + source_id).encode()).hexdigest()
    return "il:" + digest[:24]


def _registration(swimmer) -> str:
    return (swimmer.usa_swimming_id or "").strip().upper()


def _fallback(swimmer, meet_id: str) -> tuple:
    profile = swimmer_profile(swimmer)
    if profile:
        return ("fallback", profile, (swimmer.team_code or "").strip().upper())
    return ("fallback", meet_id, original_pseudonym(swimmer))


class _UnionFind:
    def __init__(self) -> None:
        self.parent: dict[tuple, tuple] = {}

    def find(self, node: tuple) -> tuple:
        self.parent.setdefault(node, node)
        if self.parent[node] != node:
            self.parent[node] = self.find(self.parent[node])
        return self.parent[node]

    def union(self, left: tuple, right: tuple) -> None:
        a, b = self.find(left), self.find(right)
        if a != b:
            self.parent[max(a, b)] = min(a, b)


class IllinoisIdentityResolver:
    def __init__(self, observations: list[tuple[str, int, object]]) -> None:
        # Two registration IDs with the same name/DOB/sex in one year are not
        # enough evidence to merge people across a change in ID formats.
        ids_by_profile_year: dict[tuple, set[str]] = defaultdict(set)
        for _, year, swimmer in observations:
            profile, registration = swimmer_profile(swimmer), _registration(swimmer)
            if profile and registration:
                ids_by_profile_year[(profile, year)].add(registration)
        self.ambiguous_profiles = {
            profile for (profile, _), registrations in ids_by_profile_year.items()
            if len(registrations) > 1
        }

        union = _UnionFind()
        for meet_id, _, swimmer in observations:
            registration, profile = _registration(swimmer), swimmer_profile(swimmer)
            source = ("registration", registration) if registration else _fallback(swimmer, meet_id)
            union.find(source)
            if profile and profile not in self.ambiguous_profiles:
                union.union(source, ("profile", profile))

        registrations: dict[tuple, set[str]] = defaultdict(set)
        profiles: dict[tuple, set[tuple]] = defaultdict(set)
        years: dict[tuple, set[int]] = defaultdict(set)
        demographics: dict[tuple, set[tuple]] = defaultdict(set)
        for meet_id, year, swimmer in observations:
            registration, profile = _registration(swimmer), swimmer_profile(swimmer)
            source = ("registration", registration) if registration else _fallback(swimmer, meet_id)
            root = union.find(source)
            if registration:
                registrations[root].add(registration)
            if profile:
                profiles[root].add(profile)
                demographics[root].add((profile[2], profile[3]))
            years[root].add(year)
        conflicts = [root for root, values in demographics.items() if len(values) > 1]
        if conflicts:
            raise ValueError(f"HY3 identity graph has {len(conflicts)} conflicting birth-date/sex components")

        self._registration_ids: dict[str, str] = {}
        self._registration_profiles: dict[str, set[tuple[str, str, str, str]]] = defaultdict(set)
        self._profile_ids: dict[tuple, str] = {}
        self._fallback_ids: dict[tuple, str] = {}
        self._aliases: dict[str, str] = {}
        roots = {union.find(node) for node in union.parent}
        canonical: dict[tuple, str] = {}
        for root in roots:
            source = min(registrations[root]) if registrations[root] else json.dumps(min(profiles[root]), separators=(",", ":"))
            digest = hashlib.sha256(("illinois-championships-v1\0" + source).encode()).hexdigest()
            canonical[root] = "il:" + digest[:24]
        for meet_id, _, swimmer in observations:
            registration, profile = _registration(swimmer), swimmer_profile(swimmer)
            source = ("registration", registration) if registration else _fallback(swimmer, meet_id)
            swimmer_id = canonical[union.find(source)]
            if registration:
                self._registration_ids[registration] = swimmer_id
                if profile:
                    self._registration_profiles[registration].add(profile)
            else:
                self._fallback_ids[source] = swimmer_id
            if profile and profile not in self.ambiguous_profiles:
                self._profile_ids[profile] = swimmer_id
            prior = original_pseudonym(swimmer)
            if prior in self._aliases and self._aliases[prior] != swimmer_id:
                raise ValueError("A source swimmer ID resolved to multiple canonical swimmers")
            self._aliases[prior] = swimmer_id

        self.metrics = {
            "ambiguous_exact_profiles_not_linked": len(self.ambiguous_profiles),
            "registration_alias_count": len(self._registration_ids),
            "source_pseudonym_alias_count": len(self._aliases),
            "canonical_swimmer_count": len(roots),
            "swimmers_spanning_2020_to_2025_gap": sum(
                any(year <= 2020 for year in dates) and any(year >= 2025 for year in dates)
                for dates in years.values()
            ),
        }

    def id_for_swimmer(self, swimmer, meet_id: str) -> tuple[str, bool]:
        registration = _registration(swimmer)
        if registration:
            return self._registration_ids[registration], False
        profile = swimmer_profile(swimmer)
        if profile and profile not in self.ambiguous_profiles:
            return self._profile_ids[profile], True
        return self._fallback_ids[_fallback(swimmer, meet_id)], True

    def id_for_registration(self, registration: str) -> str | None:
        return self._registration_ids.get((registration or "").strip().upper())

    def profiles_for_registration(self, registration: str) -> set[tuple[str, str, str, str]]:
        return set(self._registration_profiles.get((registration or "").strip().upper(), set()))

    def id_for_profile(self, first: str, last: str, birth_date, gender: str) -> str | None:
        profile = profile_key(first, last, birth_date, gender)
        return self._profile_ids.get(profile)

    def aliases(self) -> list[dict[str, str]]:
        return [
            {"source_swimmer_id": source, "swimmer_id": target}
            for source, target in sorted(self._aliases.items())
        ]


def build_identity_resolver(sources: list[tuple[str, int, Path]]) -> IllinoisIdentityResolver:
    observations = []
    for meet_id, year, path in sources:
        meet = parse_hy3(path).meet
        for swimmer in meet.swimmers.values():
            team = meet.teams.get(swimmer.team_code)
            region = (getattr(team, "region", "") or "").strip().upper()
            gender = str(getattr(swimmer.gender, "value", swimmer.gender)).upper()
            if region == "IL" and gender in {"M", "F"} and swimmer.age:
                observations.append((meet_id, year, swimmer))
    return IllinoisIdentityResolver(observations)
