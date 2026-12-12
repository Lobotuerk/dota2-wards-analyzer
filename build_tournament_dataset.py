"""
Dataset builder for Dota 2 Patch 7.42a tournament matches:
- DreamLeague Season 30 (League ID 20635)
- BLAST SLAM IX (League ID 20208)
"""

import os
import json
import time
from typing import Dict, List, Optional
import requests
from opendota_api import OpenDotaAPI


def collect_pro_match_ids(max_matches_per_league: int = 40) -> Dict[str, List[int]]:
    """
    Collect match IDs for DreamLeague Season 30 and BLAST Slam IX.
    """
    dl_ids = []
    blast_ids = []
    last_id = None

    print("Querying OpenDota for tournament match IDs...")
    for _ in range(25):
        url = 'https://api.opendota.com/api/proMatches'
        if last_id:
            url += f'?less_than_match_id={last_id}'

        try:
            r = requests.get(url, timeout=15)
            if r.status_code != 200:
                break
            data = r.json()
            if not data:
                break

            for m in data:
                lid = m.get('leagueid')
                mid = m.get('match_id')
                if lid == 20635 and len(dl_ids) < max_matches_per_league:
                    dl_ids.append(mid)
                elif lid == 20208 and len(blast_ids) < max_matches_per_league:
                    blast_ids.append(mid)

            last_id = data[-1]['match_id']
            if len(dl_ids) >= max_matches_per_league and len(blast_ids) >= max_matches_per_league:
                break
            time.sleep(0.5)
        except Exception as e:
            print(f"Warning during match collection: {e}")
            break

    print(f"Collected {len(dl_ids)} DreamLeague Season 30 match IDs.")
    print(f"Collected {len(blast_ids)} BLAST SLAM IX match IDs.")
    return {'dreamleague': dl_ids, 'blast': blast_ids}


def download_and_verify_matches(match_ids: List[int], api: OpenDotaAPI,
                                target_count: int = 35) -> List[Dict]:
    """
    Download and verify parsed matches containing valid ward logs.
    """
    verified_matches = []
    print(f"\nDownloading and caching matches (target: {target_count})...")

    for i, mid in enumerate(match_ids, 1):
        data = api.get_match_data(mid, use_cache=True)
        if not data:
            continue

        has_obs = any('obs_log' in p and p['obs_log'] for p in data.get('players', []))
        if has_obs:
            obs_cnt = sum(len(p.get('obs_log', [])) for p in data.get('players', []))
            verified_matches.append({
                'match_id': mid,
                'league_id': data.get('leagueid'),
                'duration': data.get('duration', 0),
                'total_obs': obs_cnt,
                'radiant_team_id': data.get('radiant_team_id'),
                'dire_team_id': data.get('dire_team_id'),
                'radiant_name': data.get('radiant_name', 'Radiant'),
                'dire_name': data.get('dire_name', 'Dire')
            })
            print(f"  [{len(verified_matches)}/{target_count}] Match {mid} verified (Obs: {obs_cnt})")

        if len(verified_matches) >= target_count:
            break

        time.sleep(0.3)

    return verified_matches


def main():
    api = OpenDotaAPI()
    os.makedirs("data", exist_ok=True)

    match_dict = collect_pro_match_ids(max_matches_per_league=30)
    all_target_ids = match_dict['dreamleague'] + match_dict['blast']

    verified = download_and_verify_matches(all_target_ids, api, target_count=35)

    out_file = "data/tournament_matches.json"
    with open(out_file, 'w', encoding='utf-8') as f:
        json.dump(verified, f, indent=2)

    print(f"\n✓ Saved {len(verified)} verified pro matches to {out_file}!")


if __name__ == "__main__":
    main()
