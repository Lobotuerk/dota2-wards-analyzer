"""
OpenDota API client for fetching and extracting Dota 2 match and ward data.
"""

import os
import json
import time
from typing import Dict, List, Optional, Tuple
import requests


class OpenDotaAPI:
    """
    Client for interacting with the OpenDota API with caching, rate limit handling,
    and extraction of ward placement and lifespan events from parsed replays.
    """

    BASE_URL = "https://api.opendota.com/api"

    def __init__(self, api_key: Optional[str] = None, cache_dir: Optional[str] = ".cache"):
        """
        Initialize the OpenDota API client.

        Args:
            api_key: Optional API key for higher rate limits.
            cache_dir: Optional directory path to cache match JSON files.
        """
        self.api_key = api_key
        self.cache_dir = cache_dir
        self.session = requests.Session()
        if api_key:
            self.session.params = {'api_key': api_key}

        if self.cache_dir:
            os.makedirs(os.path.join(self.cache_dir, "matches"), exist_ok=True)
            os.makedirs(os.path.join(self.cache_dir, "players"), exist_ok=True)

    def _get_match_cache_path(self, match_id: int) -> Optional[str]:
        if not self.cache_dir:
            return None
        return os.path.join(self.cache_dir, "matches", f"{match_id}.json")

    def get_match_data(self, match_id: int, use_cache: bool = True) -> Optional[Dict]:
        """
        Fetch detailed match data from OpenDota API or local cache.

        Args:
            match_id: The match ID to fetch.
            use_cache: Whether to use cached JSON if available.

        Returns:
            Dictionary containing match data or None if failed.
        """
        cache_path = self._get_match_cache_path(match_id)
        if use_cache and cache_path and os.path.isfile(cache_path):
            try:
                with open(cache_path, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception as e:
                print(f"Warning: Failed reading cache for match {match_id}: {e}")

        url = f"{self.BASE_URL}/matches/{match_id}"
        max_retries = 3
        backoff = 2

        for attempt in range(max_retries):
            try:
                response = self.session.get(url, timeout=20)
                if response.status_code == 429:
                    wait_time = backoff ** (attempt + 1)
                    print(f"Rate limited (HTTP 429). Retrying in {wait_time}s...")
                    time.sleep(wait_time)
                    continue

                response.raise_for_status()
                match_data = response.json()

                # Add team names if available
                match_data = self._add_team_names(match_data)

                # Save to cache if enabled
                if use_cache and cache_path:
                    try:
                        with open(cache_path, "w", encoding="utf-8") as f:
                            json.dump(match_data, f)
                    except Exception as e:
                        print(f"Warning: Failed writing cache for match {match_id}: {e}")

                return match_data

            except requests.exceptions.RequestException as e:
                print(f"Error fetching match data for {match_id} (attempt {attempt + 1}/{max_retries}): {e}")
                if attempt == max_retries - 1:
                    return None
                time.sleep(1)

        return None

    def get_player_matches(self, account_id: int, limit: int = 50,
                           project: Optional[List[str]] = None,
                           use_cache: bool = True) -> List[Dict]:
        """
        Fetch a player's recent matches from OpenDota API.

        Args:
            account_id: Steam32 account ID of the player.
            limit: Maximum number of matches to retrieve.
            project: Optional list of fields to project/filter.
            use_cache: Whether to cache the player's match history.

        Returns:
            List of match summary dictionaries.
        """
        cache_path = None
        if self.cache_dir:
            cache_path = os.path.join(self.cache_dir, "players", f"{account_id}_matches.json")
            if use_cache and os.path.isfile(cache_path):
                try:
                    with open(cache_path, "r", encoding="utf-8") as f:
                        return json.load(f)
                except Exception:
                    pass

        url = f"{self.BASE_URL}/players/{account_id}/matches"
        params: Dict = {"limit": limit}
        if project:
            params["project"] = project

        try:
            response = self.session.get(url, params=params, timeout=20)
            response.raise_for_status()
            matches = response.json()

            if use_cache and cache_path:
                try:
                    with open(cache_path, "w", encoding="utf-8") as f:
                        json.dump(matches, f)
                except Exception:
                    pass

            return matches
        except requests.exceptions.RequestException as e:
            print(f"Error fetching player matches for account {account_id}: {e}")
            return []

    def request_parse(self, match_id: int) -> Optional[Dict]:
        """
        Request OpenDota to parse a match replay.

        Args:
            match_id: The match ID to request parse for.

        Returns:
            API response dictionary or None if failed.
        """
        url = f"{self.BASE_URL}/request/{match_id}"
        try:
            response = self.session.post(url, timeout=10)
            response.raise_for_status()
            return response.json()
        except requests.exceptions.RequestException as e:
            print(f"Error requesting parse for match {match_id}: {e}")
            return None

    def extract_ward_data(self, match_data: Dict) -> List[Dict]:
        """
        Extract ward placement events with precise coordinates and lifespans.

        Wards are extracted from players' obs_log and sen_log, and correlated with
        obs_left_log and sen_left_log using entity handles (ehandle) to determine
        lifespan and deward status.

        Args:
            match_data: Complete match data from OpenDota API.

        Returns:
            List of ward placement events with coordinates and metadata.
        """
        if not match_data:
            return []

        match_id = match_data.get('match_id')
        duration = match_data.get('duration', 0)
        players = match_data.get('players', [])

        # Build map of hero_id -> team and hero_id -> player_slot for deward attribution
        hero_team = {}
        for p in players:
            slot = p.get('player_slot', 0)
            is_radiant = p.get('isRadiant')
            if is_radiant is None:
                is_radiant = (slot & 128) == 0
            team = 'radiant' if is_radiant else 'dire'
            hero_id = p.get('hero_id')
            if hero_id:
                hero_team[hero_id] = team

        # Build index of left/expiry events by (player_slot, ehandle) and ward type
        # obs_left_log and sen_left_log record when wards die or expire
        left_events_by_ehandle: Dict[Tuple[int, int], Dict] = {}

        for p in players:
            slot = p.get('player_slot', 0)
            for left_event in p.get('obs_left_log', []):
                ehandle = left_event.get('ehandle')
                if ehandle is not None:
                    left_events_by_ehandle[(slot, ehandle)] = left_event

            for left_event in p.get('sen_left_log', []):
                ehandle = left_event.get('ehandle')
                if ehandle is not None:
                    left_events_by_ehandle[(slot, ehandle)] = left_event

        ward_events: List[Dict] = []

        for p in players:
            slot = p.get('player_slot', 0)
            is_radiant = p.get('isRadiant')
            if is_radiant is None:
                is_radiant = (slot & 128) == 0
            team = 'radiant' if is_radiant else 'dire'
            account_id = p.get('account_id')
            hero_id = p.get('hero_id')

            # Process Observer Wards (max natural duration: 360 seconds)
            for log_entry in p.get('obs_log', []):
                event = self._build_ward_event(
                    ward_type='observer',
                    log_entry=log_entry,
                    match_id=match_id,
                    match_duration=duration,
                    player_slot=slot,
                    team=team,
                    account_id=account_id,
                    hero_id=hero_id,
                    left_events=left_events_by_ehandle,
                    max_duration=360
                )
                if event:
                    ward_events.append(event)

            # Process Sentry Wards (max natural duration: 420 seconds)
            for log_entry in p.get('sen_log', []):
                event = self._build_ward_event(
                    ward_type='sentry',
                    log_entry=log_entry,
                    match_id=match_id,
                    match_duration=duration,
                    player_slot=slot,
                    team=team,
                    account_id=account_id,
                    hero_id=hero_id,
                    left_events=left_events_by_ehandle,
                    max_duration=420
                )
                if event:
                    ward_events.append(event)

        # Fallback for older legacy match dumps that stored ward chat objectives
        if not ward_events and 'objectives' in match_data:
            for obj in match_data['objectives']:
                obj_type = obj.get('type', '')
                if 'OBSERVER_WARD_PLACED' in obj_type or 'SENTRY_WARD_PLACED' in obj_type:
                    slot = obj.get('player_slot', 0)
                    is_rad = (slot & 128) == 0
                    ward_events.append({
                        'match_id': match_id,
                        'type': 'observer' if 'OBSERVER' in obj_type else 'sentry',
                        'time': obj.get('time', 0),
                        'player_slot': slot,
                        'account_id': None,
                        'hero_id': None,
                        'team': 'radiant' if is_rad else 'dire',
                        'x': obj.get('x'),
                        'y': obj.get('y'),
                        'z': obj.get('z'),
                        'ehandle': None,
                        'key': None,
                        'left_time': None,
                        'lifespan': None,
                        'dewarded': False,
                        'attacker': None
                    })

        return ward_events

    def _build_ward_event(self, ward_type: str, log_entry: Dict, match_id: Optional[int],
                          match_duration: int, player_slot: int, team: str,
                          account_id: Optional[int], hero_id: Optional[int],
                          left_events: Dict[Tuple[int, int], Dict],
                          max_duration: int) -> Optional[Dict]:
        """
        Build a standardized ward event dictionary from a raw log entry and correlate with death event.
        """
        x = log_entry.get('x')
        y = log_entry.get('y')
        if x is None or y is None:
            return None

        placed_time = log_entry.get('time', 0)
        ehandle = log_entry.get('ehandle')

        left_event = left_events.get((player_slot, ehandle)) if ehandle is not None else None

        left_time = None
        lifespan = None
        dewarded = False
        attacker = None

        if left_event:
            left_time = left_event.get('time')
            if left_time is not None:
                lifespan = max(0, left_time - placed_time)
                attacker = left_event.get('attackername')
                # If died significantly before max duration (< max - 10s), it was dewarded/killed
                if lifespan < (max_duration - 10):
                    dewarded = True
        else:
            # Ward survived until end of match (or was placed shortly before match ended)
            lifespan = max(0, match_duration - placed_time)
            dewarded = False

        return {
            'match_id': match_id,
            'type': ward_type,
            'team': team,
            'player_slot': player_slot,
            'account_id': account_id,
            'hero_id': hero_id,
            'hero_name': self.get_hero_name(hero_id) if hero_id else None,
            'time': placed_time,
            'x': float(x),
            'y': float(y),
            'z': log_entry.get('z'),
            'ehandle': ehandle,
            'key': log_entry.get('key'),
            'left_time': left_time,
            'lifespan': lifespan,
            'dewarded': dewarded,
            'attacker': attacker
        }

    def get_ward_events_from_log(self, match_data: Dict) -> List[Dict]:
        """
        Deprecated alias for extract_ward_data to maintain backwards compatibility.
        extract_ward_data now extracts all ward placements directly from the match logs.
        """
        return []

    def _add_team_names(self, match_data: Dict) -> Dict:
        """
        Add team names to match data if available.
        """
        radiant_team_id = match_data.get('radiant_team_id')
        dire_team_id = match_data.get('dire_team_id')

        if radiant_team_id:
            radiant_team = self._get_team_info(radiant_team_id)
            if radiant_team:
                match_data['radiant_team_name'] = radiant_team.get('name', f'Team {radiant_team_id}')
                match_data['radiant_team_tag'] = radiant_team.get('tag', '')

        if dire_team_id:
            dire_team = self._get_team_info(dire_team_id)
            if dire_team:
                match_data['dire_team_name'] = dire_team.get('name', f'Team {dire_team_id}')
                match_data['dire_team_tag'] = dire_team.get('tag', '')

        return match_data

    def _get_team_info(self, team_id: int) -> Optional[Dict]:
        """
        Fetch team information from OpenDota API.
        """
        url = f"{self.BASE_URL}/teams/{team_id}"
        try:
            response = self.session.get(url, timeout=10)
            response.raise_for_status()
            return response.json()
        except requests.exceptions.RequestException:
            return None

    def get_recent_matches(self, limit: int = 10) -> List[Dict]:
        """
        Get a list of recent public matches.
        """
        url = f"{self.BASE_URL}/publicMatches"
        try:
            response = self.session.get(url, timeout=10)
            response.raise_for_status()
            matches = response.json()
            return matches[:limit]
        except requests.exceptions.RequestException as e:
            print(f"Error fetching recent matches: {e}")
            return []

    def get_heroes_map(self, use_cache: bool = True) -> Dict[int, str]:
        """
        Fetch mapping from hero ID to localized hero name (e.g. 1 -> 'Anti-Mage').
        Caches results locally in .cache/heroes.json.
        """
        cache_path = os.path.join(self.cache_dir, "heroes.json") if self.cache_dir else None
        if use_cache and cache_path and os.path.isfile(cache_path):
            try:
                with open(cache_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    return {int(k): v for k, v in data.items()}
            except Exception:
                pass

        url = f"{self.BASE_URL}/heroes"
        try:
            response = self.session.get(url, timeout=10)
            response.raise_for_status()
            heroes_list = response.json()
            heroes_map = {int(h['id']): h['localized_name'] for h in heroes_list}

            if use_cache and cache_path:
                try:
                    with open(cache_path, "w", encoding="utf-8") as f:
                        json.dump(heroes_map, f)
                except Exception:
                    pass

            return heroes_map
        except Exception:
            # Fallback to static mapping if API fails
            return self._get_fallback_heroes()

    def get_hero_name(self, hero_id: int) -> str:
        """
        Get localized hero name for a given hero ID.
        """
        if not hasattr(self, '_heroes_cache') or not self._heroes_cache:
            self._heroes_cache = self.get_heroes_map()
        return self._heroes_cache.get(hero_id, f"Hero {hero_id}")

    @staticmethod
    def _get_fallback_heroes() -> Dict[int, str]:
        return {
            1: "Anti-Mage", 2: "Axe", 3: "Bane", 4: "Bloodseeker", 5: "Crystal Maiden",
            6: "Drow Ranger", 7: "Earthshaker", 8: "Juggernaut", 9: "Mirana", 10: "Morphling",
            11: "Shadow Fiend", 12: "Phantom Lancer", 13: "Puck", 14: "Pudge", 15: "Razor",
            16: "Sand King", 17: "Storm Spirit", 18: "Sven", 19: "Tiny", 20: "Vengeful Spirit",
            21: "Windranger", 22: "Zeus", 23: "Kunkka", 25: "Lina", 26: "Lion",
            27: "Shadow Shaman", 28: "Slardar", 29: "Tidehunter", 30: "Witch Doctor", 31: "Lich",
            32: "Riki", 33: "Enigma", 34: "Tinker", 35: "Sniper", 36: "Necrophos",
            37: "Warlock", 38: "Beastmaster", 39: "Queen of Pain", 40: "Venomancer", 41: "Faceless Void",
            42: "Wraith King", 43: "Death Prophet", 44: "Phantom Assassin", 45: "Pugna", 46: "Templar Assassin",
            47: "Viper", 48: "Luna", 49: "Dragon Knight", 50: "Dazzle", 51: "Clockwerk",
            52: "Leshrac", 53: "Nature's Prophet", 54: "Lifestealer", 55: "Dark Seer", 56: "Clinkz",
            57: "Omniknight", 58: "Enchantress", 59: "Huskar", 60: "Night Stalker", 61: "Broodmother",
            62: "Bounty Hunter", 63: "Weaver", 64: "Jakiro", 65: "Batrider", 66: "Chen",
            67: "Spectre", 68: "Ancient Apparition", 69: "Doom", 70: "Ursa", 71: "Spirit Breaker",
            72: "Gyrocopter", 73: "Alchemist", 74: "Invoker", 75: "Silencer", 76: "Outworld Destroyer",
            77: "Lycan", 78: "Brewmaster", 79: "Shadow Demon", 80: "Lone Druid", 81: "Chaos Knight",
            82: "Meepo", 83: "Treant Protector", 84: "Ogre Magi", 85: "Undying", 86: "Rubick",
            87: "Disruptor", 88: "Nyx Assassin", 89: "Naga Siren", 90: "Keeper of the Light", 91: "Io",
            92: "Visage", 93: "Slark", 94: "Medusa", 95: "Troll Warlord", 96: "Centaur Warrunner",
            97: "Magnus", 98: "Timbersaw", 99: "Bristleback", 100: "Tusk", 101: "Skywrath Mage",
            102: "Abaddon", 103: "Elder Titan", 104: "Legion Commander", 105: "Techies", 106: "Ember Spirit",
            107: "Earth Spirit", 108: "Underlord", 109: "Terrorblade", 110: "Phoenix", 111: "Oracle",
            112: "Winter Wyvern", 113: "Arc Warden", 114: "Monkey King", 119: "Dark Willow", 120: "Pangolier",
            121: "Grimstroke", 123: "Hoodwink", 126: "Void Spirit", 128: "Snapfire", 129: "Mars",
            131: "Ringmaster", 135: "Dawnbreaker", 136: "Marci", 137: "Primal Beast", 138: "Muerta", 145: "Kez"
        }

    def search_matches(self, **kwargs) -> List[Dict]:
        """
        Search for matches with specific criteria using the OpenDota explorer endpoint.
        """
        url = f"{self.BASE_URL}/explorer"
        try:
            response = self.session.get(url, params=kwargs, timeout=15)
            response.raise_for_status()
            return response.json()
        except requests.exceptions.RequestException as e:
            print(f"Error searching matches: {e}")
            return []
