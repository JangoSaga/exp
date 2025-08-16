

import os
import csv
import json
import time
import random
import requests
import logging
from pathlib import Path
from datetime import datetime, timedelta, date
from typing import List, Dict, Optional, Tuple
import pandas as pd
from bs4 import BeautifulSoup

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('data_collection.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class FloodDataCollector:
    """Main class for collecting flood and weather data."""
    
    def __init__(self, data_dir: str = "data"):
        self.base_dir = Path(__file__).parent.absolute()
        self.data_dir = self.base_dir / data_dir
        self.data_dir.mkdir(exist_ok=True)
        
        # API keys from environment variables
        self.weather_api_key = os.environ.get('WEATHER_API_KEY')
        
        # Rate limiting
        self.last_api_call = 0
        self.min_api_interval = 1.1  # seconds between API calls
        
        # Data storage
        self.flood_data = []
        self.no_flood_data = []
        self.cities_data = []
        
        # Load Maharashtra cities coordinates
        self.city_coordinates = self._load_city_coordinates()
    
    def _load_city_coordinates(self) -> Dict[str, Dict]:
        """Load Maharashtra city coordinates from CSV file."""
        try:
            coordinates_file = self.base_dir / 'maharashtra_cities.csv'
            city_coords = {}
            
            if coordinates_file.exists():
                with open(coordinates_file, 'r', encoding='utf-8') as f:
                    reader = csv.DictReader(f)
                    for row in reader:
                        city_coords[row['city'].strip().lower()] = {
                            'lat': float(row['latitude']),
                            'lon': float(row['longitude']),
                            'name': row['city'].strip()
                        }
                logger.info(f"Loaded coordinates for {len(city_coords)} Maharashtra cities")
            else:
                logger.warning(f"City coordinates file not found: {coordinates_file}")
                logger.warning("Please create maharashtra_cities.csv with columns: city,latitude,longitude")
                
            return city_coords
        except Exception as e:
            logger.error(f"Error loading city coordinates: {str(e)}")
            return {}
        
    def _rate_limit_check(self):
        """Ensure we don't exceed API rate limits."""
        current_time = time.time()
        time_since_last_call = current_time - self.last_api_call
        
        if time_since_last_call < self.min_api_interval:
            sleep_time = self.min_api_interval - time_since_last_call
            time.sleep(sleep_time)
        
        self.last_api_call = time.time()
    
    def scrape_flood_data(self, max_pages: int = 10) -> List[Dict]:
        """
        Scrape flood data from floodlist.com with improved error handling.
        
        Args:
            max_pages: Maximum number of pages to scrape
            
        Returns:
            List of flood incidents with location and date
        """
        logger.info("Starting flood data scraping...")
        flood_incidents = []
        
        base_url = "http://floodlist.com/tag/india"
        
        try:
            for page in range(1, max_pages + 1):
                url = f"{base_url}?page={page}" if page > 1 else base_url
                
                try:
                    response = requests.get(url, timeout=10)
                    response.raise_for_status()
                    
                    soup = BeautifulSoup(response.content, 'html.parser')
                    articles = soup.find_all('article')
                    
                    if not articles:
                        logger.info(f"No articles found on page {page}, stopping scraping")
                        break
                    
                    for article in articles:
                        try:
                            title_element = article.find('h2', class_='entry-title')
                            date_element = article.find('time', class_='entry-date')
                            
                            if title_element and date_element:
                                title = title_element.get_text().strip()
                                date_str = date_element.get('datetime', '').split('T')[0]
                                
                                # Extract location from title (basic extraction)
                                location = self._extract_location_from_title(title)
                                
                                if location and date_str:
                                    incident = {
                                        'location': location,
                                        'date': date_str,
                                        'title': title,
                                        'source': 'floodlist.com'
                                    }
                                    flood_incidents.append(incident)
                                    
                        except Exception as e:
                            logger.warning(f"Error processing article: {str(e)}")
                            continue
                    
                    logger.info(f"Scraped page {page}, found {len(articles)} articles")
                    time.sleep(2)  # Be respectful to the server
                    
                except requests.RequestException as e:
                    logger.error(f"Error scraping page {page}: {str(e)}")
                    continue
                    
        except Exception as e:
            logger.error(f"Error in flood data scraping: {str(e)}")
        
        logger.info(f"Flood data scraping completed. Found {len(flood_incidents)} incidents")
        return flood_incidents
    
    def _extract_location_from_title(self, title: str) -> Optional[str]:
        """Extract location from flood incident title focusing on Maharashtra."""
        # Maharashtra districts and major cities
        maharashtra_locations = [
            'Satara', 'Sangli', 'Kolhapur', 'Pune', 'Nashik', 'Aurangabad', 
            'Solapur', 'Ahmednagar', 'Latur', 'Osmanabad', 'Beed', 'Jalgaon',
            'Dhule', 'Nandurbar', 'Akola', 'Amravati', 'Buldhana', 'Washim',
            'Yavatmal', 'Wardha', 'Nagpur', 'Bhandara', 'Gondia', 'Chandrapur',
            'Gadchiroli', 'Thane', 'Raigad', 'Ratnagiri', 'Sindhudurg',
            'Mumbai', 'Navi Mumbai', 'Kalyan', 'Ulhasnagar', 'Vasai', 'Virar'
        ]
        
        title_lower = title.lower()
        
        # First check for Maharashtra locations
        for location in maharashtra_locations:
            if location.lower() in title_lower:
                return location
        
        # Check for 'Maharashtra' keyword and extract nearby location
        if 'maharashtra' in title_lower:
            words = title.split()
            for i, word in enumerate(words):
                if word.lower() in ['maharashtra', 'mh']:
                    # Look for location words nearby
                    for j in range(max(0, i-3), min(len(words), i+4)):
                        if j != i and words[j].istitle():
                            return words[j]
        
        return None
    
    def get_weather_data(self, location: str, target_date: str, days_back: int = 15) -> Optional[List[float]]:
        """
        Get historical weather data for a specific location and date.
        
        Args:
            location: Location name
            target_date: Date in YYYY-MM-DD format
            days_back: Number of days before target_date to collect data
            
        Returns:
            List of weather features or None if failed
        """
        if not self.weather_api_key:
            logger.error("Weather API key not configured")
            return None
        
        try:
            self._rate_limit_check()
            
            # Calculate date range
            end_date = datetime.strptime(target_date, '%Y-%m-%d').date()
            start_date = end_date - timedelta(days=days_back)
            
            url = "https://weather.visualcrossing.com/VisualCrossingWebServices/rest/services/weatherdata/history"
            params = {
                'aggregateHours': 24 * days_back,
                'startDateTime': f"{start_date}T00:00:00",
                'endDateTime': f"{end_date}T00:00:00",
                'unitGroup': 'metric',
                'contentType': 'json',
                'location': f"{location},India",
                'key': self.weather_api_key
            }
            
            response = requests.get(url, params=params, timeout=15)
            response.raise_for_status()
            
            data = response.json()
            locations = data.get('locations', {})
            
            if not locations:
                logger.warning(f"No weather data found for {location} on {target_date}")
                return None
            
            location_key = list(locations.keys())[0]
            values = locations[location_key].get('values', [])
            
            if not values:
                logger.warning(f"No weather values found for {location} on {target_date}")
                return None
            
            # Process the weather data (taking the aggregated values)
            weather = values[0]
            
            weather_features = [
                weather.get('temp', 0),           # temperature
                weather.get('maxt', 0),           # max temperature  
                weather.get('wspd', 0),           # wind speed
                weather.get('cloudcover', 0),     # cloud cover
                weather.get('precip', 0),         # precipitation
                weather.get('humidity', 0),       # humidity
                weather.get('precipcover', 0)     # precipitation cover
            ]
            
            # Validate data
            if all(x is not None for x in weather_features):
                return weather_features
            else:
                logger.warning(f"Incomplete weather data for {location} on {target_date}")
                return None
                
        except requests.RequestException as e:
            logger.error(f"API request failed for {location} on {target_date}: {str(e)}")
            return None
        except Exception as e:
            logger.error(f"Error getting weather data for {location} on {target_date}: {str(e)}")
            return None
    
    def get_weather_data_by_coords(self, lat: float, lon: float, target_date: str, days_back: int = 15) -> Optional[List[float]]:
        """
        Get historical weather data using coordinates directly.
        
        Args:
            lat: Latitude
            lon: Longitude  
            target_date: Date in YYYY-MM-DD format
            days_back: Number of days before target_date to collect data
            
        Returns:
            List of weather features or None if failed
        """
        if not self.weather_api_key:
            logger.error("Weather API key not configured")
            return None
        
        try:
            self._rate_limit_check()
            
            # Calculate date range
            end_date = datetime.strptime(target_date, '%Y-%m-%d').date()
            start_date = end_date - timedelta(days=days_back)
            
            url = "https://weather.visualcrossing.com/VisualCrossingWebServices/rest/services/weatherdata/history"
            params = {
                'aggregateHours': 24 * days_back,
                'startDateTime': f"{start_date}T00:00:00",
                'endDateTime': f"{end_date}T00:00:00",
                'unitGroup': 'metric',
                'contentType': 'json',
                'locations': f"{lat},{lon}",
                'key': self.weather_api_key
            }
            
            response = requests.get(url, params=params, timeout=15)
            response.raise_for_status()
            
            data = response.json()
            locations = data.get('locations', {})
            
            if not locations:
                logger.warning(f"No weather data found for coordinates {lat},{lon} on {target_date}")
                return None
            
            location_key = list(locations.keys())[0]
            values = locations[location_key].get('values', [])
            
            if not values:
                logger.warning(f"No weather values found for coordinates {lat},{lon} on {target_date}")
                return None
            
            # Process the weather data (taking the aggregated values)
            weather = values[0]
            
            weather_features = [
                weather.get('temp', 0),           # temperature
                weather.get('maxt', 0),           # max temperature  
                weather.get('wspd', 0),           # wind speed
                weather.get('cloudcover', 0),     # cloud cover
                weather.get('precip', 0),         # precipitation
                weather.get('humidity', 0),       # humidity
                weather.get('precipcover', 0)     # precipitation cover
            ]
            
            # Validate data
            if all(x is not None for x in weather_features):
                return weather_features
            else:
                logger.warning(f"Incomplete weather data for coordinates {lat},{lon} on {target_date}")
                return None
                
        except requests.RequestException as e:
            logger.error(f"API request failed for coordinates {lat},{lon} on {target_date}: {str(e)}")
            return None
        except Exception as e:
            logger.error(f"Error getting weather data for coordinates {lat},{lon} on {target_date}: {str(e)}")
            return None
    
    def generate_non_flood_data(self, num_samples: int = 200) -> List[Dict]:
        """
        Generate non-flood data samples from Maharashtra cities.
        
        Args:
            num_samples: Number of non-flood samples to generate
            
        Returns:
            List of non-flood data samples
        """
        logger.info(f"Generating {num_samples} non-flood data samples for Maharashtra...")
        
        if not self.city_coordinates:
            logger.error("No city coordinates available. Cannot generate non-flood data.")
            return []
        
        maharashtra_cities = list(self.city_coordinates.keys())
        non_flood_samples = []
        current_year = datetime.now().year
        
        for i in range(num_samples):
            try:
                # Random Maharashtra city
                city_key = random.choice(maharashtra_cities)
                city_info = self.city_coordinates[city_key]
                
                # Random date in the last 3 years, avoiding monsoon season
                year = random.randint(current_year - 3, current_year - 1)
                # Avoid monsoon months (June-September) for non-flood data
                month = random.choice([1, 2, 3, 4, 5, 10, 11, 12])
                day = random.randint(1, 28)
                
                target_date = date(year, month, day).strftime('%Y-%m-%d')
                
                # Use coordinates from CSV instead of API call
                weather_data = self.get_weather_data_by_coords(
                    city_info['lat'], city_info['lon'], target_date
                )
                
                if weather_data and weather_data[4] < 20:  # Low precipitation
                    sample = {
                        'location': city_info['name'],
                        'date': target_date,
                        'weather_data': weather_data,
                        'flood': 0
                    }
                    non_flood_samples.append(sample)
                    logger.info(f"Generated non-flood sample {len(non_flood_samples)}/{num_samples} for {city_info['name']}")
                
            except Exception as e:
                logger.warning(f"Error generating non-flood sample {i}: {str(e)}")
                continue
        
        logger.info(f"Generated {len(non_flood_samples)} non-flood samples")
        return non_flood_samples
    
    def augment_data(self, data_sample: List[float], num_augmentations: int = 5) -> List[List[float]]:
        """
        Augment weather data by adding small random variations.
        
        Args:
            data_sample: Original weather data sample
            num_augmentations: Number of augmented samples to create
            
        Returns:
            List of augmented samples
        """
        augmented_samples = []
        
        for _ in range(num_augmentations):
            augmented = []
            for value in data_sample[:-1]:  # Exclude the class label
                # Add random variation (±10% of original value)
                variation = random.uniform(-0.1, 0.1) * abs(value) if value != 0 else random.uniform(-1, 1)
                augmented.append(round(value + variation, 2))
            
            # Keep the original class label
            augmented.append(data_sample[-1])
            augmented_samples.append(augmented)
        
        return augmented_samples
    
    def collect_all_data(self, flood_pages: int = 5, non_flood_samples: int = 200) -> Tuple[str, str]:
        """
        Main method to collect all training data.
        
        Args:
            flood_pages: Number of pages to scrape for flood data
            non_flood_samples: Number of non-flood samples to generate
            
        Returns:
            Tuple of (flood_data_file, non_flood_data_file) paths
        """
        logger.info("Starting comprehensive data collection...")
        
        # 1. Scrape flood incidents
        flood_incidents = self.scrape_flood_data(max_pages=flood_pages)
        
        # 2. Get weather data for flood incidents
        flood_weather_data = []
        for i, incident in enumerate(flood_incidents):
            try:
                weather_data = self.get_weather_data(incident['location'], incident['date'])
                if weather_data:
                    sample = weather_data + [1]  # 1 for flood
                    flood_weather_data.append(sample)
                    logger.info(f"Processed flood incident {i+1}/{len(flood_incidents)}")
                else:
                    logger.warning(f"No weather data for flood incident: {incident}")
            except Exception as e:
                logger.error(f"Error processing flood incident {i}: {str(e)}")
                continue
        
        # 3. Generate non-flood data
        non_flood_samples_data = self.generate_non_flood_data(non_flood_samples)
        non_flood_weather_data = []
        for sample in non_flood_samples_data:
            weather_sample = sample['weather_data'] + [0]  # 0 for no flood
            non_flood_weather_data.append(weather_sample)
        
        # 4. Save raw data
        flood_file = self.data_dir / 'flood_data_raw.csv'
        non_flood_file = self.data_dir / 'non_flood_data_raw.csv'
        
        self._save_to_csv(flood_weather_data, flood_file, 
                         ['temp', 'maxt', 'wspd', 'cloudcover', 'precip', 'humidity', 'precipcover', 'flood'])
        
        self._save_to_csv(non_flood_weather_data, non_flood_file,
                         ['temp', 'maxt', 'wspd', 'cloudcover', 'precip', 'humidity', 'precipcover', 'flood'])
        
        # 5. Apply data augmentation
        logger.info("Applying data augmentation...")
        augmented_flood_data = []
        augmented_non_flood_data = []
        
        for sample in flood_weather_data:
            augmented_flood_data.append(sample)
            augmented_samples = self.augment_data(sample, num_augmentations=10)
            augmented_flood_data.extend(augmented_samples)
        
        for sample in non_flood_weather_data:
            augmented_non_flood_data.append(sample)
            augmented_samples = self.augment_data(sample, num_augmentations=10)
            augmented_non_flood_data.extend(augmented_samples)
        
        # 6. Combine and save final training data
        all_training_data = augmented_flood_data + augmented_non_flood_data
        final_file = self.data_dir / 'training_data_final.csv'
        
        self._save_to_csv(all_training_data, final_file,
                         ['temp', 'maxt', 'wspd', 'cloudcover', 'precip', 'humidity', 'precipcover', 'class'])
        
        logger.info(f"Data collection completed!")
        logger.info(f"Flood samples: {len(augmented_flood_data)}")
        logger.info(f"Non-flood samples: {len(augmented_non_flood_data)}")
        logger.info(f"Total training samples: {len(all_training_data)}")
        logger.info(f"Final training data saved to: {final_file}")
        
        return str(flood_file), str(non_flood_file)
    
    def _save_to_csv(self, data: List[List], filename: Path, headers: List[str]):
        """Save data to CSV file."""
        try:
            with open(filename, 'w', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                writer.writerow(headers)
                writer.writerows(data)
            logger.info(f"Data saved to {filename}")
        except Exception as e:
            logger.error(f"Error saving data to {filename}: {str(e)}")
    
    def get_current_forecast_data(self, cities_file: str = None) -> str:
        """
        Get current forecast data for plotting cities.
        
        Args:
            cities_file: Path to cities CSV file
            
        Returns:
            Path to generated forecast data file
        """
        logger.info("Generating current forecast data for Maharashtra cities...")
        
        if not self.city_coordinates:
            logger.error("No city coordinates available. Cannot generate forecast data.")
            return ""
        
        forecast_data = []
        
        for city_key, city_info in self.city_coordinates.items():
            try:
                city_name = city_info['name']
                lat = city_info['lat']
                lon = city_info['lon']
                
                # Get current forecast data
                weather_data = self._get_current_forecast(lat, lon)
                if weather_data:
                    forecast_data.append(weather_data)
                    logger.info(f"Got forecast data for {city_name}")
                else:
                    logger.warning(f"No forecast data for {city_name}")
                
            except Exception as e:
                logger.error(f"Error getting forecast for {city_info}: {str(e)}")
                continue
        
        # Save forecast data
        forecast_file = self.data_dir / 'current_forecast.csv'
        self._save_to_csv(forecast_data, forecast_file,
                         ['temp', 'maxt', 'wspd', 'cloudcover', 'precip', 'humidity'])
        
        return str(forecast_file)
    
    def _get_current_forecast(self, lat: float, lon: float) -> Optional[List[float]]:
        """Get current forecast data for given coordinates."""
        if not self.weather_api_key:
            return None
        
        try:
            self._rate_limit_check()
            
            url = "https://weather.visualcrossing.com/VisualCrossingWebServices/rest/services/weatherdata/forecast"
            params = {
                'locations': f"{lat},{lon}",
                'aggregateHours': 24,
                'unitGroup': 'metric',
                'shortColumnNames': False,
                'contentType': 'json',
                'key': self.weather_api_key
            }
            
            response = requests.get(url, params=params, timeout=15)
            response.raise_for_status()
            
            data = response.json()
            locations = data.get('locations', {})
            
            if not locations:
                return None
            
            location_key = list(locations.keys())[0]
            values = locations[location_key].get('values', [])
            
            if not values:
                return None
            
            # Calculate averages over the forecast period (up to 15 days)
            total_days = min(len(values), 15)
            final = [0, 0, 0, 0, 0, 0]  # temp, maxt, wspd, cloudcover, precip, humidity
            
            for day_data in values[:total_days]:
                final[0] += day_data.get('temp', 0)
                final[1] = max(final[1], day_data.get('maxt', 0))
                final[2] += day_data.get('wspd', 0)
                final[3] += day_data.get('cloudcover', 0)
                final[4] += day_data.get('precip', 0)
                final[5] += day_data.get('humidity', 0)
            
            # Calculate averages
            final[0] /= total_days
            final[2] /= total_days
            final[3] /= total_days
            final[5] /= total_days
            
            return final
            
        except Exception as e:
            logger.error(f"Error getting current forecast for {lat}, {lon}: {str(e)}")
            return None


def main():
    """Main function to run data collection."""
    print("FloodML Data Collection System")
    print("=" * 40)
    
    # Check for required environment variables
    if not os.environ.get('WEATHER_API_KEY'):
        print("ERROR: WEATHER_API_KEY environment variable not set")
        print("Please set your Visual Crossing Weather API key")
        return
    
    collector = FloodDataCollector()
    
    try:
        # Collect all training data
        flood_file, non_flood_file = collector.collect_all_data(
            flood_pages=10,  # Scrape more pages for more data
            non_flood_samples=300  # Generate more non-flood samples
        )
        
        print(f"\nData collection completed successfully!")
        print(f"Flood data: {flood_file}")
        print(f"Non-flood data: {non_flood_file}")
        
        # Generate current forecast data for plotting
        forecast_file = collector.get_current_forecast_data()
        print(f"Current forecast data: {forecast_file}")
        
    except KeyboardInterrupt:
        print("\nData collection interrupted by user")
    except Exception as e:
        print(f"Error during data collection: {str(e)}")
        logger.error(f"Main execution error: {str(e)}")


if __name__ == "__main__":
    main()