import requests
import json
import time
from typing import Dict, List, Optional, Tuple
import pandas as pd

class OpenDotaAPI:
    """
    A class to interact with the OpenDota API for fetching match data,
    specifically focused on ward placement information.
    """
    
    BASE_URL = "https://api.opendota.com/api"
    
    def __init__(self, api_key: Optional[str] = None):
        """
        Initialize the OpenDota API client.
        
        Args:
            api_key: Optional API key for higher rate limits
        """
        self.api_key = api_key
        self.session = requests.Session()
        if api_key:
            self.session.params = {'api_key': api_key}
    
    def get_match_data(self, match_id: int) -> Optional[Dict]:
        """
        Fetch detailed match data from OpenDota API.
        
        Args:
            match_id: The match ID to fetch data for
            
        Returns:
            Dictionary containing match data or None if failed
        """
        url = f"{self.BASE_URL}/matches/{match_id}"
        
        try:
            response = self.session.get(url)
            response.raise_for_status()
            match_data = response.json()
            
            # Add team names if available
            match_data = self._add_team_names(match_data)
            
            return match_data
        except requests.exceptions.RequestException as e:
            print(f"Error fetching match data: {e}")
            return None
    
    def _add_team_names(self, match_data: Dict) -> Dict:
        """
        Add team names to match data if available.
        
        Args:
            match_data: Match data from API
            
        Returns:
            Match data with team names added
        """
        # Check if team data is available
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
        
        Args:
            team_id: Team ID to fetch
            
        Returns:
            Team information or None if failed
        """
        url = f"{self.BASE_URL}/teams/{team_id}"
        
        try:
            response = self.session.get(url)
            response.raise_for_status()
            return response.json()
        except requests.exceptions.RequestException:
            return None
    
    def extract_ward_data(self, match_data: Dict) -> List[Dict]:
        """
        Extract ward placement data from match data.
        
        Args:
            match_data: Complete match data from OpenDota API
            
        Returns:
            List of ward placement events
        """
        ward_events = []
        
        if 'objectives' not in match_data:
            print("No objectives data found in match")
            return ward_events
        
        for objective in match_data['objectives']:
            if objective['type'] in ['CHAT_MESSAGE_OBSERVER_WARD_PLACED', 
                                   'CHAT_MESSAGE_SENTRY_WARD_PLACED']:
                ward_events.append({
                    'type': 'observer' if 'OBSERVER' in objective['type'] else 'sentry',
                    'time': objective['time'],
                    'player': objective.get('player_slot', -1),
                    'team': 'radiant' if objective.get('player_slot', 0) < 5 else 'dire',
                    'x': objective.get('x'),
                    'y': objective.get('y')
                })
        
        # Also check for ward events in the log
        if 'radiant_gold_adv' in match_data and 'picks_bans' in match_data:
            # Sometimes ward data is in different format, let's also check players data
            for i, player in enumerate(match_data.get('players', [])):
                if 'obs_placed' in player:
                    # This gives us aggregate data, but we can still use it
                    pass
        
        return ward_events
    
    def get_ward_events_from_log(self, match_data: Dict) -> List[Dict]:
        """
        Extract ward events from the match log if available.
        
        Args:
            match_data: Complete match data from OpenDota API
            
        Returns:
            List of ward placement events with coordinates
        """
        ward_events = []
        
        # Check if we have parsed data with coordinates
        if 'radiant_gold_adv' not in match_data:
            print("Match replay not parsed - no coordinate data available")
            return ward_events
        
        # Look for ward placement in objectives
        for objective in match_data.get('objectives', []):
            if 'ward' in objective.get('type', '').lower():
                ward_events.append({
                    'type': self._determine_ward_type(objective),
                    'time': objective.get('time', 0),
                    'player_slot': objective.get('player_slot', -1),
                    'team': 'radiant' if objective.get('player_slot', 0) < 5 else 'dire',
                    'x': objective.get('x'),
                    'y': objective.get('y')
                })
        
        return ward_events
    
    def _determine_ward_type(self, objective: Dict) -> str:
        """
        Determine ward type from objective data.
        
        Args:
            objective: Objective event data
            
        Returns:
            Ward type ('observer' or 'sentry')
        """
        obj_type = objective.get('type', '').lower()
        if 'observer' in obj_type or 'obs' in obj_type:
            return 'observer'
        elif 'sentry' in obj_type or 'sent' in obj_type:
            return 'sentry'
        else:
            return 'unknown'
    
    def get_recent_matches(self, limit: int = 10) -> List[Dict]:
        """
        Get a list of recent public matches.
        
        Args:
            limit: Number of matches to fetch
            
        Returns:
            List of recent match data
        """
        url = f"{self.BASE_URL}/publicMatches"
        
        try:
            response = self.session.get(url)
            response.raise_for_status()
            matches = response.json()
            return matches[:limit]
        except requests.exceptions.RequestException as e:
            print(f"Error fetching recent matches: {e}")
            return []
    
    def search_matches(self, **kwargs) -> List[Dict]:
        """
        Search for matches with specific criteria.
        
        Args:
            **kwargs: Search parameters (hero_id, game_mode, skill, etc.)
            
        Returns:
            List of matching games
        """
        url = f"{self.BASE_URL}/explorer"
        
        try:
            response = self.session.get(url, params=kwargs)
            response.raise_for_status()
            return response.json()
        except requests.exceptions.RequestException as e:
            print(f"Error searching matches: {e}")
            return []

# Example usage and testing
if __name__ == "__main__":
    # Initialize the API client
    api = OpenDotaAPI()
    
    # Example match ID (you can replace with any valid match ID)
    match_id = 7000000000  # Example match ID
    
    print(f"Fetching data for match {match_id}...")
    match_data = api.get_match_data(match_id)
    
    if match_data:
        print(f"Match duration: {match_data.get('duration', 0)} seconds")
        print(f"Radiant win: {match_data.get('radiant_win', False)}")
        
        # Extract ward data
        ward_events = api.extract_ward_data(match_data)
        ward_log_events = api.get_ward_events_from_log(match_data)
        
        print(f"Found {len(ward_events)} ward events in objectives")
        print(f"Found {len(ward_log_events)} ward events in log")
        
        # Display some ward events
        for i, event in enumerate(ward_events[:5]):
            print(f"Ward {i+1}: {event}")
    else:
        print("Failed to fetch match data")