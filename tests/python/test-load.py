import numpy as np
import swarm
import time

def create_uniform_dataset(num_rows=10000, num_dimensions=100):
    print(f"Creating uniform dataset: N={num_rows} x D={num_dimensions}")
    dataset = np.random.uniform(-1.0, 1.0, size=(num_rows, num_dimensions)).astype(np.float32)
    print(f"Dataset created: shape={dataset.shape}, dtype={dataset.dtype}")
    print(f"Data range: [{dataset.min():.4f}, {dataset.max():.4f}]")
    return dataset

# in linked list style
def create_random_graph(num_rows, degree):
    graph = np.random.randint(0, num_rows, size=(num_rows, degree+1)).astype(np.uint32)
    graph[:,0] = degree
    return graph

def test_swarm_cpu_loading(dataset, max_degree):
    num_rows, num_dimensions = dataset.shape
    space = "l2"     # L2 distance metric
    
    print(f"\nInitializing SwarmCPU:")
    print(f"  - Dataset size: {num_rows}")
    print(f"  - Dimensions: {num_dimensions}")
    print(f"  - Max degree: {max_degree}")
    print(f"  - Distance metric: {space}")
    
    try:
        # Initialize SwarmCPU index
        index = swarm.SwarmCPU(num_rows, num_dimensions, max_degree, space)
        
        # Load dataset in batches (optional, for large datasets)
        batch_size = 10000
        print(f"\nLoading dataset in batches of {batch_size}...")
        start_time = time.time()
        total_loaded = 0
        for i in range(0, num_rows, batch_size):
            end_idx = min(i + batch_size, num_rows)
            batch = dataset[i:end_idx]
            index.add_items(batch)
            total_loaded += batch.shape[0]
        load_time = time.time() - start_time
        print(f"✓ Dataset loading complete! ({load_time:.4f}s)")
        return index
        
    except Exception as e:
        print(f"❌ Error during SwarmCPU operations: {e}")
        raise

def test_swarm_graph(index, graph):
    num_rows = graph.shape[0]
    try:
        # Load dataset in batches (optional, for large datasets)
        batch_size = 10000
        print(f"\nLoading graph in batches of {batch_size}...")
        start_time = time.time()
        total_loaded = 0
        for i in range(0, num_rows, batch_size):
            end_idx = min(i + batch_size, num_rows)
            batch = dataset[i:end_idx]
            index.add_items(batch)
            total_loaded += batch.shape[0]
        load_time = time.time() - start_time
        print(f"✓ Graph loading complete! ({load_time:.4f}s)")
        return index
        
    except Exception as e:
        print(f"❌ Error during SwarmCPU operations: {e}")
        raise

def test_load_graph_path(index):
    graph_path = "/users/cfoste18/data/cfoste18/ICDE-2025/data/graph-MSSPACEV_1M-d-64-fixed-hsp.bin"
    try:
        print(f"\nLoading graph from path...")
        index.load_graph(graph_path)
        print(f"✓ Graph loading complete!")
        return index
        
    except Exception as e:
        print(f"❌ Error during SwarmCPU operations: {e}")
        raise

def test_search(index, queries):
    try:
        print(f"\nSearching on graph...")
        # set_params(k, beam_width, max_iterations)
        index.set_params(3, 32, 10000)
        print(f"✓ set params!")
        neighbors,distances = index.search(queries)
        print(f"✓ search complete!")
        print(neighbors)
        print(distances)
        
    except Exception as e:
        print(f"❌ Error during SwarmCPU operations: {e}")
        raise


if __name__ == "__main__":
    print("SWARM CPU DATASET LOADING TEST")
    N = 1000000
    D = 100
    max_degree = 64  # Maximum number of neighbors per node
    dataset = create_uniform_dataset(num_rows=N, num_dimensions=D)
    index = test_swarm_cpu_loading(dataset, max_degree)
    # graph = create_random_graph(N, max_degree)
    index = test_load_graph_path(index)
    queries = create_uniform_dataset(num_rows=10, num_dimensions=D)
    test_search(index, queries)

        
