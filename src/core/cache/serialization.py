"""
Cache Serialization System

Handles hybrid pickle + JSON serialization for persistent caching.
"""

import json
import pickle
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np


class CacheSerializer:
    """Handles serialization/deserialization for cache system."""

    @staticmethod
    def save_result(result_object: Any, base_path: Path, metadata: Optional[Dict[str, Any]] = None) -> None:
        """
        Save result object using hybrid pickle + JSON approach.

        Args:
            result_object: Result object to cache
            base_path: Base path without extension (e.g., 'layer_2_permutation')
            metadata: Additional metadata for JSON summary
        """
        pickle_path = base_path.with_suffix(".pkl")
        json_path = base_path.with_suffix(".json")

        # Save complete object as pickle
        with open(pickle_path, "wb") as f:
            pickle.dump(result_object, f)

        # Create JSON summary for human inspection
        json_summary = CacheSerializer._create_json_summary(result_object, metadata)

        with open(json_path, "w") as f:
            json.dump(json_summary, f, indent=2, sort_keys=True)

    @staticmethod
    def load_result(base_path: Path) -> Any:
        """
        Load result object from pickle file.

        Args:
            base_path: Base path without extension

        Returns:
            Loaded result object

        Raises:
            FileNotFoundError: If pickle file doesn't exist
            pickle.UnpicklingError: If pickle file is corrupted
        """
        pickle_path = base_path.with_suffix(".pkl")

        if not pickle_path.exists():
            raise FileNotFoundError(f"Cache file not found: {pickle_path}")

        try:
            with open(pickle_path, "rb") as f:
                return pickle.load(f)
        except (pickle.UnpicklingError, EOFError) as e:
            raise pickle.UnpicklingError(f"Corrupted cache file: {pickle_path}") from e

    @staticmethod
    def load_summary(base_path: Path) -> Dict[str, Any]:
        """
        Load JSON summary for human inspection.

        Args:
            base_path: Base path without extension

        Returns:
            Parsed JSON summary. Kept as a mapping: its keys depend on the cached
            object's attributes and are persisted on disk.

        Raises:
            FileNotFoundError: If JSON file doesn't exist
            json.JSONDecodeError: If JSON file is corrupted
        """
        json_path = base_path.with_suffix(".json")

        if not json_path.exists():
            raise FileNotFoundError(f"Summary file not found: {json_path}")

        try:
            with open(json_path, "r") as f:
                return json.load(f)
        except json.JSONDecodeError as e:
            raise json.JSONDecodeError(f"Corrupted summary file: {json_path}", e.doc, e.pos) from e

    @staticmethod
    def cache_exists(base_path: Path) -> bool:
        """
        Check if cache files exist for the given base path.

        Args:
            base_path: Base path without extension

        Returns:
            True if both pickle and JSON files exist
        """
        pickle_path = base_path.with_suffix(".pkl")
        json_path = base_path.with_suffix(".json")

        return pickle_path.exists() and json_path.exists()

    @staticmethod
    def _create_json_summary(result_object: Any, metadata: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        Create human-readable JSON summary from result object.

        Args:
            result_object: Result object to summarize
            metadata: Additional metadata

        Returns:
            JSON-serializable summary dictionary
        """
        summary = {
            "object_type": type(result_object).__name__,
            "timestamp": datetime.now().isoformat(),
            "cache_version": "1.0.0",
        }

        # Add metadata if provided
        if metadata:
            summary["metadata"] = CacheSerializer._convert_for_json(metadata)

        # Extract key information based on object type
        if hasattr(result_object, "__dict__"):
            # Extract key attributes from dataclass/object
            obj_dict = result_object.__dict__ if hasattr(result_object, "__dict__") else {}

            for key, value in obj_dict.items():
                if key.startswith("_"):
                    continue  # Skip private attributes

                # Convert value for JSON compatibility
                json_value = CacheSerializer._convert_for_json(value)

                # Limit large arrays/lists in summary
                if isinstance(json_value, list) and len(json_value) > 10:
                    summary[key] = {
                        "type": "array",
                        "length": len(json_value),
                        "first_10": json_value[:10],
                        "sample_stats": CacheSerializer._array_stats(json_value)
                        if all(isinstance(x, (int, float)) for x in json_value[:100])
                        else None,
                    }
                else:
                    summary[key] = json_value

        elif isinstance(result_object, dict):
            # Handle dictionary objects
            for key, value in result_object.items():
                if isinstance(key, str) and not key.startswith("_"):
                    summary[key] = CacheSerializer._convert_for_json(value)

        return summary

    @staticmethod
    def _convert_for_json(obj: Any) -> Any:
        """
        Convert object to JSON-serializable format.

        Args:
            obj: Object to convert

        Returns:
            JSON-serializable object
        """
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.bool_):
            return bool(obj)
        elif isinstance(obj, np.ndarray):
            if obj.size <= 1000:  # Only convert small arrays
                return obj.tolist()
            else:
                return {
                    "type": "numpy_array",
                    "shape": obj.shape,
                    "dtype": str(obj.dtype),
                    "size": obj.size,
                    "sample": obj.flat[:10].tolist() if obj.size > 0 else [],
                }
        elif isinstance(obj, (tuple, list)):
            return [CacheSerializer._convert_for_json(item) for item in obj]
        elif isinstance(obj, dict):
            return {key: CacheSerializer._convert_for_json(value) for key, value in obj.items()}
        elif hasattr(obj, "__dict__"):
            # Handle objects with attributes
            return {
                "type": type(obj).__name__,
                "attributes": {
                    k: CacheSerializer._convert_for_json(v) for k, v in obj.__dict__.items() if not k.startswith("_")
                },
            }
        else:
            # For other types, try to convert or use string representation
            try:
                json.dumps(obj)  # Test if already JSON serializable
                return obj
            except (TypeError, ValueError):
                return str(obj)

    @staticmethod
    def _array_stats(arr: list) -> Dict[str, float]:
        """
        Calculate basic statistics for numeric arrays.

        Args:
            arr: List of numeric values

        Returns:
            Dictionary with basic statistics
        """
        try:
            arr_array = np.array(arr)
            return {
                "mean": float(np.mean(arr_array)),
                "std": float(np.std(arr_array)),
                "min": float(np.min(arr_array)),
                "max": float(np.max(arr_array)),
                "median": float(np.median(arr_array)),
            }
        except (ValueError, TypeError):
            # Intended fallback: the stats only decorate a human-readable summary of a
            # list that is not purely numeric (ragged/mixed); mark them as unavailable.
            return {"error": "Could not calculate statistics"}
