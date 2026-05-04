import requests
from typing import Tuple, Dict, Any, List, Iterable, Optional, Callable
from concurrent.futures import ThreadPoolExecutor, as_completed

class GraphHopperRouter:
    def __init__(
        self,
        base_url: str = "http://localhost:8989",
        profile: str = "cp_truck_40t",
        points_encoded: bool = True,
        instructions: bool = False,
        calc_points: bool = True,
        elevation: bool = False,
        details: List[str] = None,
        timeout: int = 30,
        max_workers: int = 4,
    ):
        self.base_url = base_url
        self.route_url = f"{base_url}/route"
        self.isochrone_url = f"{base_url}/isochrone"
        self.matrix_url = f"{base_url}/matrix"
        self.spt_url = f"{base_url}/spt"
        self.profile = profile
        self.points_encoded = points_encoded
        self.instructions = instructions
        self.calc_points = calc_points
        self.elevation = elevation
        self.details = [] if details is None else details
        self.timeout = timeout
        self.max_workers = max_workers
        # Use session for connection pooling
        self.session = requests.Session()
        adapter = requests.adapters.HTTPAdapter(
            pool_connections=max_workers,
            pool_maxsize=max_workers * 2,
            max_retries=3
        )
        self.session.mount('http://', adapter)
        self.session.mount('https://', adapter)


    ## Single route request
    def route(
        self,
        origin: Tuple[float, float],
        destination: Tuple[float, float],
    ) -> Dict[str, Any]:
        """Request a single route from origin to destination and return the parsed route result."""
        params = {
            "point": [
                f"{origin[1]},{origin[0]}",
                f"{destination[1]},{destination[0]}",
            ],
            "profile": self.profile,
            "points_encoded": str(self.points_encoded).lower(),
            "instructions": str(self.instructions).lower(),
            "calc_points": str(self.calc_points).lower(),
            "elevation": str(self.elevation).lower(),
        }

        for detail in self.details:
            params.setdefault("details", []).append(detail)

        try:
            response = self.session.get(
                self.route_url,
                params=params,
                timeout=self.timeout,
            )
            response.raise_for_status()
            return self._parse_response(response.json())
        except requests.exceptions.HTTPError as e:
            # Provide more context for routing failures
            error_msg = f"Routing failed for {origin} -> {destination}: {str(e)}"
            if response.status_code == 400:
                try:
                    error_detail = response.json()
                    if 'message' in error_detail:
                        error_msg += f" - {error_detail['message']}"
                except:
                    pass
            raise Exception(error_msg)


    ## Get isochrone polygon
    def isochrone(
        self,
        point: Tuple[float, float],
        time_limit: int,
        reverse_flow: bool = False,
        buckets: int = 1,
    ) -> Dict[str, Any]:
        """
        Get isochrone polygon from GraphHopper.
        
        :param point: (lon, lat) coordinates
        :param time_limit: Time limit in seconds
        :param reverse_flow: If True, calculate reverse isochrone
        :param buckets: Number of isochrone buckets
        :return: GeoJSON response from GraphHopper
        """
        params = {
            "point": f"{point[1]},{point[0]}",  # GraphHopper expects lat,lon
            "profile": self.profile,
            "time_limit": time_limit,
            "buckets": buckets,
        }
        
        if reverse_flow:
            params["reverse_flow"] = "true"
        
        try:
            response = self.session.get(
                self.isochrone_url,
                params=params,
                timeout=self.timeout,
            )
            response.raise_for_status()
            return response.json()
        except requests.exceptions.HTTPError as e:
            error_msg = f"Isochrone request failed for {point}: {str(e)}"
            raise Exception(error_msg)
    
    # Get matrix response
    def matrix(
        self,
        from_point: Iterable[str],
        to_point: Iterable[str],
        out_array: str = "times",
    ) -> Dict[str, Any]:
        """
        Get matrix response from GraphHopper.
        
        :param from_point: Origin point as "lat,lon" string
        :param to_point: Iterable of destination points as "lat,lon" strings
        :param out_array: Type of output array ("times", "distances", etc.)
        :return: JSON response from GraphHopper
        """
        params = {
            "profile": self.profile,
            "from_point": list(from_point),
            "to_point": list(to_point),
            "out_array": out_array,
        }
        
        try:
            response = self.session.get(
                self.matrix_url,
                params=params,
                timeout=self.timeout,
            )
            response.raise_for_status()
            return response.json()
        except requests.exceptions.HTTPError as e:
            error_msg = f"Matrix request failed for {from_point} to {to_point}: {str(e)}"
            raise Exception(error_msg)

    def spt(
        self,
        point: Tuple[float, float], # (lon, lat) coordinates
        reverse_flow: bool = True,
        time_limit: int = 180,  # seconds
        columns: Tuple[str, str, str] = ('edge_id', 'longitude', 'latitude'),
        profile: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Get shortest path tree (SPT) from GraphHopper.

        :param point: (lon, lat) coordinates
        :param reverse_flow: If True, calculate reverse SPT
        :param time_limit: Time limit in seconds
        :param columns: Comma-separated string of detail columns to return
        :param profile: Optional routing profile
        :return: JSON response from GraphHopper
        """
        params = {
            "point": f"{point[1]},{point[0]}",  # GraphHopper expects lat,lon
            "time_limit": time_limit,
            "columns": ",".join(columns) if isinstance(columns, (tuple, list)) else columns,
            "reverse_flow": str(reverse_flow).lower(),
            "profile": profile if profile else self.profile,
        }

        try:
            response = self.session.get(
                self.spt_url,
                params=params,
                timeout=self.timeout,
            )
            response.raise_for_status()
            return response  # Return raw response object for CSV parsing
        except requests.exceptions.HTTPError as e:
            error_msg = f"SPT request failed for {point}: {str(e)}"
            raise Exception(error_msg)


    ## Batch route multiple OD pairs
    def route_batch(
        self,
        origins: List[Tuple[float, float]],
        destinations: List[Tuple[float, float]],
        progress_callback: Optional[Callable[[int], None]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Batch route multiple OD pairs.

        :param origins: List of (lon, lat) origin coordinates
        :param destinations: List of (lon, lat) destination coordinates
        :param progress_callback: Optional callback function called after each completed route
        :return: List of routing results (aligned with input order)
        """
        if len(origins) != len(destinations):
            raise ValueError("origins and destinations must have same length")
        
        n = len(origins)
        results = [None] * n  # Pre-allocate to preserve order

        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            future_to_idx = {
                executor.submit(self.route, origins[i], destinations[i]): i
                for i in range(n)
            }

            for future in as_completed(future_to_idx):
                idx = future_to_idx[future]
                try:
                    results[idx] = future.result()
                except Exception as e:
                    results[idx] = {"error": str(e)}
                
                if progress_callback:
                    progress_callback(1)

        return results


    ## Parse GraphHopper response
    def _parse_response(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Parse a raw GraphHopper JSON response into a structured route dictionary."""
        path = data["paths"][0]

        total_distance_m = path["distance"]
        total_time_ms = path["time"]

        # ----- geometry -----
        route_coordinates = None
        if not self.points_encoded:
            route_coordinates = path["points"]["coordinates"]  # [[lat, lon, elevation], ...]

        # ----- segment details -----
        # Combine distance and time into single array: [[from_idx, to_idx, distance_m, time_ms], ...]
        details = path.get("details", {})
        dist_details = details.get("distance", [])
        time_details = details.get("time", [])
        edge_id_details = details.get("edge_id", [])
        road_environment = details.get("road_environment", [])
        
        # Merge distance and time details
        segments = []
        for i in range(len(dist_details)):
            if i < len(time_details):
                # Both distance and time available: [from, to, distance_m, time_ms]
                segments.append([dist_details[i][0], dist_details[i][1], dist_details[i][2], time_details[i][2]])
            else:
                # Only distance available: [from, to, distance_m, None]
                segments.append([dist_details[i][0], dist_details[i][1], dist_details[i][2], None])
        
        # Extract edge IDs from details (format: [[from_idx, to_idx, edge_id], ...])
        edge_ids = [detail[2] for detail in edge_id_details] if edge_id_details else []

        # Keep road environment details with full structure [[from_idx, to_idx, env_type], ...]
        road_environment_details = road_environment if road_environment else []

        return {
            "total_distance_m": total_distance_m,
            "total_time_ms": total_time_ms,
            "route_coordinates": route_coordinates,  # full route geometry
            "segments": segments,  # [[from, to, distance_m, time_ms], ...]
            "edge_ids": edge_ids,  # [edge_id1, edge_id2, ...]
            "road_environment": road_environment_details  # [[from, to, env_type], ...]
        }
