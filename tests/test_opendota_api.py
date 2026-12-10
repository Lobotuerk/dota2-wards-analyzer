"""
Unit tests for OpenDotaAPI client and ward extraction.
"""

import pytest
from opendota_api import OpenDotaAPI


def test_extract_ward_data_from_player_logs():
    api = OpenDotaAPI(cache_dir=None)

    fake_match = {
        'match_id': 12345678,
        'duration': 1800,
        'players': [
            {
                'player_slot': 0,
                'isRadiant': True,
                'account_id': 11111,
                'hero_id': 63,
                'obs_log': [
                    {'time': 23, 'x': 110.0, 'y': 171.9, 'z': 129, 'ehandle': 1001, 'key': '[110,172]'},
                    {'time': 400, 'x': 125.0, 'y': 130.0, 'z': 128, 'ehandle': 1002, 'key': '[125,130]'}
                ],
                'sen_log': [
                    {'time': 50, 'x': 100.0, 'y': 100.0, 'z': 128, 'ehandle': 2001, 'key': '[100,100]'}
                ],
                'obs_left_log': [
                    # Expired naturally after 360 seconds
                    {'time': 383, 'ehandle': 1001, 'attackername': 'npc_dota_hero_weaver'},
                    # Dewarded early after 60 seconds by enemy
                    {'time': 460, 'ehandle': 1002, 'attackername': 'npc_dota_hero_disruptor'}
                ],
                'sen_left_log': [
                    {'time': 470, 'ehandle': 2001, 'attackername': 'npc_dota_hero_weaver'}
                ]
            },
            {
                'player_slot': 128,
                'isRadiant': False,
                'account_id': 22222,
                'hero_id': 78,
                'obs_log': [
                    # Survived until match end
                    {'time': 1600, 'x': 150.0, 'y': 150.0, 'z': 130, 'ehandle': 3001, 'key': '[150,150]'}
                ],
                'sen_log': [],
                'obs_left_log': [],
                'sen_left_log': []
            }
        ]
    }

    wards = api.extract_ward_data(fake_match)

    assert len(wards) == 4

    # Ward 1: Natural expiration
    w1 = [w for w in wards if w['ehandle'] == 1001][0]
    assert w1['type'] == 'observer'
    assert w1['team'] == 'radiant'
    assert w1['account_id'] == 11111
    assert w1['hero_id'] == 63
    assert w1['time'] == 23
    assert w1['x'] == 110.0
    assert w1['y'] == 171.9
    assert w1['lifespan'] == 360
    assert w1['dewarded'] is False

    # Ward 2: Dewarded early
    w2 = [w for w in wards if w['ehandle'] == 1002][0]
    assert w2['type'] == 'observer'
    assert w2['lifespan'] == 60
    assert w2['dewarded'] is True
    assert w2['attacker'] == 'npc_dota_hero_disruptor'

    # Ward 3: Sentry
    w3 = [w for w in wards if w['ehandle'] == 2001][0]
    assert w3['type'] == 'sentry'
    assert w3['team'] == 'radiant'
    assert w3['lifespan'] == 420
    assert w3['dewarded'] is False

    # Ward 4: Dire observer survived to end
    w4 = [w for w in wards if w['ehandle'] == 3001][0]
    assert w4['type'] == 'observer'
    assert w4['team'] == 'dire'
    assert w4['account_id'] == 22222
    assert w4['hero_id'] == 78
    assert w4['hero_name'] == "Brewmaster"
    assert w4['lifespan'] == 200  # 1800 - 1600
    assert w4['dewarded'] is False


def test_hero_name_resolution():
    api = OpenDotaAPI(cache_dir=None)
    assert api.get_hero_name(1) == "Anti-Mage"
    assert api.get_hero_name(63) == "Weaver"
    assert api.get_hero_name(87) == "Disruptor"
    assert api.get_hero_name(128) == "Snapfire"
    assert api.get_hero_name(9999) == "Hero 9999"
