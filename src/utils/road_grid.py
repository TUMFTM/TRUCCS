import math
import random as rndm
import json
import pickle
from shapely.geometry import LineString, Point, Polygon, MultiPolygon, MultiPoint
from shapely.ops import split, linemerge, transform, substring
from tqdm import tqdm
import requests
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor, as_completed
from multiprocessing import Pool, cpu_count
import os
import sys
import ast

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))


def build_nuts3_road_grids(gdf_nuts_filtered, graphhopper_url, profile='car', grid_size_m=1000, cache_file=None, n_workers=10, transformer=None, transformer_reverse=None, router=None):
    """
    Build road presence grids for all NUTS3 regions with caching.
    
    Returns:
        Dictionary mapping NUTS3 code to list of road cell coordinates
    """
    # Try to load from cache
    if cache_file and os.path.exists(cache_file):
        print(f"Road grid cache found: {cache_file}")
        print(f"Skipping generation, loading from cache...")
        try:
            with open(cache_file, 'rb') as f:
                nuts3_road_grids = pickle.load(f)
            print(f"Loaded {len(nuts3_road_grids)} NUTS3 regions from cache")
            return nuts3_road_grids
        except Exception as e:
            print(f"Cache load failed: {e}, rebuilding...")
       
    nuts3_road_grids = {}
    
    print(f"Building road presence grids ({grid_size_m}m resolution) for NUTS3 regions...")
    print(f"Using parallel processing with {n_workers} workers per region...")
    
    def process_region(row):
        """Process a single NUTS3 region."""
        nuts3_code = row['NUTS_ID']
        geom = row['geometry']
        
        road_cells = _build_road_grid_for_nuts3(
            geom, graphhopper_url, profile, grid_size_m,
            transformer=transformer, transformer_reverse=transformer_reverse,
            n_workers=n_workers, router=router
        )
        
        if len(road_cells) > 0:
            return nuts3_code, {
                'cells': road_cells,
                'grid_size_m': grid_size_m
            }
        return nuts3_code, None
    
    # Process regions in parallel using threads
    with ThreadPoolExecutor(max_workers=n_workers) as executor:
        futures = {executor.submit(process_region, row): idx 
                   for idx, row in gdf_nuts_filtered.iterrows()}
        
        for future in tqdm(as_completed(futures), total=len(futures), desc="Building grids"):
            try:
                nuts3_code, region_data = future.result()
                if region_data is not None:
                    nuts3_road_grids[nuts3_code] = region_data
            except Exception as e:
                print(f"Error processing region: {e}")
    
    print(f"Built grids for {len(nuts3_road_grids)} NUTS3 regions")
    
    # Save to cache
    if cache_file:
        print(f"Saving road grids to cache: {cache_file}")
        os.makedirs(os.path.dirname(cache_file), exist_ok=True)
        with open(cache_file, 'wb') as f:
            pickle.dump(nuts3_road_grids, f)
        print(f"Cache saved successfully")
    
    return nuts3_road_grids


def _build_road_grid_for_nuts3(nuts3_geom, graphhopper_url, profile='car', grid_size_m=1000, transformer=None, transformer_reverse=None, n_workers=10, router=None):
    """
    Build a low-resolution grid marking which cells contain roads.
    
    Args:
        nuts3_geom: Shapely geometry for NUTS3 region (EPSG:4326)
        graphhopper_url: GraphHopper server URL
        profile: Routing profile
        grid_size_m: Grid cell size in meters (default 1000m = 1km)
        transformer: pyproj Transformer 4326→projected (e.g. 3035)
        transformer_reverse: pyproj Transformer projected→4326
        
    Returns:
        List of cell geometries (Polygon/MultiPolygon) in EPSG:4326
    """
    import math
    from shapely.ops import transform as shapely_transform
    from shapely.geometry import box
    
    # Transform geometry to projected CRS (meters)
    nuts3_geom_proj = shapely_transform(transformer.transform, nuts3_geom)
    
    # Projected CRS bounds
    minx_m, miny_m, maxx_m, maxy_m = nuts3_geom_proj.bounds
    
    # Build grid cells as geometries in meters
    candidate_cells_proj = []
    y = miny_m
    while y < maxy_m:
        x = minx_m
        while x < maxx_m:
            # Create square cell geometry
            cell_square = box(x, y, x + grid_size_m, y + grid_size_m)
            
            # Clip cell to region boundary
            cell_clipped = cell_square.intersection(nuts3_geom_proj)
            
            # Only keep if there's a non-empty intersection
            if not cell_clipped.is_empty and cell_clipped.area > 0:
                candidate_cells_proj.append(cell_clipped)
            
            x += grid_size_m
        y += grid_size_m
    
    # Transform candidate cell geometries to EPSG:4326 for GraphHopper
    candidate_cells_4326 = []
    for cell_geom_proj in candidate_cells_proj:
        cell_geom_4326 = shapely_transform(transformer_reverse.transform, cell_geom_proj)
        candidate_cells_4326.append(cell_geom_4326)
    
    # Test all candidates: prefer provided router (blocking requests-based),
    # otherwise use the blocking requests-based tester.
    road_cells = []
    if len(candidate_cells_4326) > 0:
        if router is not None:
            road_cells = _test_cells_with_router(
                candidate_cells_4326, router, profile, max_workers=min(len(candidate_cells_4326), max(1, n_workers))
            )
        else:
            road_cells = _test_cells_with_requests(
                candidate_cells_4326, graphhopper_url, profile, max_workers=min(len(candidate_cells_4326), max(1, n_workers))
            )
    
    return road_cells


def _test_cells_with_requests(candidate_cells, graphhopper_url, profile, max_workers=10, timeout=2):
    """Test cells using blocking `requests` calls in threads.

    Returns list of cell geometries that contain roads according to SPT response.
    """
    session = requests.Session()
    adapter = requests.adapters.HTTPAdapter(pool_connections=max_workers, pool_maxsize=max_workers * 2, max_retries=2)
    session.mount('http://', adapter)
    session.mount('https://', adapter)

    def test_cell(cell_geom):
        try:
            random_point = _get_random_point_in_geom(cell_geom, max_attempts=10)
            if random_point is None:
                return None

            lon, lat = random_point.x, random_point.y
            url = f"{graphhopper_url}/spt"
            params = {
                'profile': profile,
                'point': f"{lat},{lon}",
                'time_limit': '1',
                'reverse_flow': 'false'
            }

            resp = session.get(url, params=params, timeout=timeout)
            if resp.status_code == 200:
                try:
                    data = resp.json()
                except Exception:
                    return None
                if len(data.get('edges', [])) > 0 or len(data.get('vertices', [])) > 1:
                    return cell_geom
            return None
        except Exception:
            return None

    results = []
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futures = [ex.submit(test_cell, cell) for cell in candidate_cells]
        for fut in as_completed(futures):
            try:
                r = fut.result()
                if r is not None:
                    results.append(r)
            except Exception:
                pass

    try:
        session.close()
    except Exception:
        pass

    return results


def _test_cells_with_router(candidate_cells, router, profile, max_workers=10):
    """Test cells using a provided GraphHopperRouter (blocking requests.Session).

    Returns list of cell geometries that contain roads according to SPT response.
    """
    def test_cell(cell_geom):
        try:
            random_point = _get_random_point_in_geom(cell_geom, max_attempts=10)
            if random_point is None:
                return None

            # GraphHopperRouter.spt expects (lon, lat)
            point = (random_point.x, random_point.y)
            resp = router.spt(point, reverse=True, time_limit=1, columns="edge_id", profile=profile)
            # GraphHopperRouter.spt returns a requests.Response object
            try:
                data = resp.json()
            except Exception:
                return None

            if len(data.get('edges', [])) > 0 or len(data.get('vertices', [])) > 1:
                return cell_geom
            return None
        except Exception:
            return None

    results = []
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futures = [ex.submit(test_cell, cell) for cell in candidate_cells]
        for fut in as_completed(futures):
            try:
                r = fut.result()
                if r is not None:
                    results.append(r)
            except Exception:
                pass
    return results


def assign_random_coordinate(nuts3_code, nuts3_geom_lookup, nuts3_road_grids=None):
    """Assign a random coordinate within a NUTS3 region."""
    # If road grid available, sample from road cells
    if nuts3_road_grids and nuts3_code in nuts3_road_grids:
        region = nuts3_road_grids[nuts3_code]
        cells = region.get('cells', [])
        if len(cells) > 0:
            # Pick a random cell geometry
            cell_geom = rndm.choice(cells)
            # Sample a random point within that cell
            pt = _get_random_point_in_geom(cell_geom)
            if pt:
                return pt.x, pt.y
    
    # Fallback to geometry-based sampling
    geom = nuts3_geom_lookup.get(nuts3_code)
    if geom:
        pt = _get_random_point_in_geom(geom)
        if pt:
            return pt.x, pt.y
    return None, None


def _get_random_point_in_geom(geom, max_attempts=100):
    """Get a random point within a geometry."""
    # Ensure there is a list of polygons
    if isinstance(geom, MultiPolygon):
        polygons = list(geom.geoms)
    elif isinstance(geom, Polygon):
        polygons = [geom]
    else:
        return None

    for _ in range(max_attempts):
        # Randomly pick one polygon (weighted by area for MultiPolygon)
        poly = rndm.choice(polygons)
        minx, miny, maxx, maxy = poly.bounds
        p = Point(rndm.uniform(minx, maxx), rndm.uniform(miny, maxy))
        if p.within(poly) or poly.contains(p):  # inside or on border
            return p
    return None  # fallback if no point found