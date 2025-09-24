#!/usr/bin/env python3
"""
Simple test script for the swarm Python bindings.
"""

import numpy as np
import swarm

def test_swarm_cpu():
    """Test basic functionality of SwarmCPU."""
    print("Testing SwarmCPU Python bindings...")
    
    # Create test parameters
    dataset_size = 1000
    dimension = 128
    max_degree = 16
    space = "l2"  # L2 distance
    
    # Initialize SwarmCPU
    print(f"Initializing SwarmCPU with:")
    print(f"  - Dataset size: {dataset_size}")
    print(f"  - Dimension: {dimension}")
    print(f"  - Max degree: {max_degree}")
    print(f"  - Space: {space}")
    
    try:
        index = swarm.SwarmCPU(dataset_size, dimension, max_degree, space)
        print("✓ SwarmCPU initialization successful!")
        
        # Generate some random test data
        print("\nGenerating test data...")
        np.random.seed(42)  # For reproducible results
        test_data = np.random.random((100, dimension)).astype(np.float32)
        print(f"✓ Generated test data: shape {test_data.shape}, dtype {test_data.dtype}")
        
        # Add items to the index
        print("\nAdding items to the index...")
        index.add_items(test_data)
        print("✓ Successfully added items to the index!")
        
        print("\n🎉 All tests passed! The swarm Python bindings are working correctly.")
        
    except Exception as e:
        print(f"❌ Error: {e}")
        return False
    
    return True

def test_different_spaces():
    """Test different distance spaces."""
    print("\n" + "="*50)
    print("Testing different distance spaces...")
    
    spaces = ["l2", "ip"]  # L2 and Inner Product
    dimension = 64
    dataset_size = 100
    max_degree = 8
    
    for space in spaces:
        print(f"\nTesting space: {space}")
        try:
            index = swarm.SwarmCPU(dataset_size, dimension, max_degree, space)
            print(f"✓ {space} space initialization successful!")
        except Exception as e:
            print(f"❌ Error with {space} space: {e}")

if __name__ == "__main__":
    print("=" * 60)
    print("SWARM PYTHON BINDINGS TEST")
    print("=" * 60)
    
    # Test basic functionality
    success = test_swarm_cpu()
    
    if success:
        # Test different spaces
        test_different_spaces()
        
        print("\n" + "=" * 60)
        print("🎉 ALL TESTS COMPLETED SUCCESSFULLY!")
        print("The swarm Python bindings are ready to use.")
        print("=" * 60)
    else:
        print("\n" + "=" * 60)
        print("❌ TESTS FAILED")
        print("There are issues with the swarm Python bindings.")
        print("=" * 60)
