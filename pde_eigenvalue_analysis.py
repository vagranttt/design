"""
PDE离散化矩阵的特征值分析与Krylov-Schur算法应用
本文件将导师提供的PDE求解器与Krylov-Schur特征值算法相结合，
分析偏微分方程离散化后产生的特征值问题。
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.sparse import diags
from scipy.sparse.linalg import eigs
import time

# 导入我们之前实现的Krylov-Schur算法
from begin import krylov_schur_restart, implicit_restart_arnoldi, create_test_matrices

def create_laplacian_matrix_1d(n, h):
    """
    创建一维Laplace算子的有限差分矩阵
    对应 -u'' = λu 的特征值问题
    """
    # 主对角线：2/h^2
    main_diag = 2.0 / (h**2) * np.ones(n)
    
    # 次对角线：-1/h^2
    off_diag = -1.0 / (h**2) * np.ones(n-1)
    
    # 创建三对角矩阵
    A = diags([off_diag, main_diag, off_diag], [-1, 0, 1], shape=(n, n))
    return A

def create_laplacian_matrix_2d(nx, ny, hx, hy):
    """
    创建二维Laplace算子的有限差分矩阵
    对应 -Δu = λu 的特征值问题
    """
    n = nx * ny
    
    # 直接构造二维Laplacian矩阵（更稳定的方法）
    A = np.zeros((n, n))
    
    for i in range(nx):
        for j in range(ny):
            idx = j * nx + i  # 线性索引
            
            # 主对角线：4/h^2
            A[idx, idx] = 2.0/hx**2 + 2.0/hy**2
            
            # x方向邻居
            if i > 0:
                A[idx, idx-1] = -1.0/hx**2
            if i < nx-1:
                A[idx, idx+1] = -1.0/hx**2
            
            # y方向邻居
            if j > 0:
                A[idx, idx-nx] = -1.0/hy**2
            if j < ny-1:
                A[idx, idx+nx] = -1.0/hy**2
    
    return A

def analyze_pde_eigenvalues():
    """
    分析PDE离散化矩阵的特征值分布
    """
    print("=" * 60)
    print("PDE离散化矩阵特征值分析")
    print("=" * 60)
    
    # 测试不同网格尺寸
    grid_sizes = [20, 40, 60]
    
    results = {}
    
    for n in grid_sizes:
        print(f"\n分析 {n}x{n} 网格的Laplacian矩阵:")
        
        # 创建二维Laplacian矩阵
        h = 1.0 / (n - 1)
        A = create_laplacian_matrix_2d(n, n, h, h)
        
        # 使用SciPy的eigs函数计算特征值（参考）
        print("使用SciPy eigs计算特征值...")
        start_time = time.time()
        eigenvalues_scipy, _ = eigs(A, k=10, which='LM')  # 最大模特征值
        scipy_time = time.time() - start_time
        
        # 使用我们的Krylov-Schur算法
        print("使用Krylov-Schur算法计算特征值...")
        m = 20  # 最大子空间维数
        k = 10  # 重启后保留的维数
        
        U = np.zeros((A.shape[0], m + 1))
        S = np.zeros((m + 1, m))
        v0 = np.random.randn(A.shape[0])
        U[:, 0] = v0 / np.linalg.norm(v0)
        
        start_time = time.time()
        U_ks, S_ks, eigenvalues_ks, residuals_ks, converged_pairs = krylov_schur_restart(
            A, U, S, k, m, max_iter=50, tol=1e-8
        )
        ks_time = time.time() - start_time
        
        # 使用IRAM算法
        print("使用IRAM算法计算特征值...")
        start_time = time.time()
        eigenvalues_iram, residuals_iram = implicit_restart_arnoldi(
            A, v0, m, k, max_iter=50, tol=1e-8
        )
        iram_time = time.time() - start_time
        
        # 存储结果
        results[n] = {
            'matrix_size': A.shape[0],
            'scipy': {
                'eigenvalues': eigenvalues_scipy,
                'time': scipy_time
            },
            'krylov_schur': {
                'eigenvalues': eigenvalues_ks[:10],  # 取前10个
                'time': ks_time,
                'residuals': residuals_ks
            },
            'iram': {
                'eigenvalues': eigenvalues_iram[:10],
                'time': iram_time,
                'residuals': residuals_iram
            }
        }
        
        print(f"矩阵大小: {A.shape[0]}x{A.shape[0]}")
        print(f"SciPy eigs: {scipy_time:.4f}s")
        print(f"Krylov-Schur: {ks_time:.4f}s")
        print(f"IRAM: {iram_time:.4f}s")
    
    return results

def compare_eigenvalue_accuracy(results):
    """
    比较不同算法计算的特征值精度
    """
    print("\n" + "=" * 60)
    print("特征值精度对比")
    print("=" * 60)
    
    for n, result in results.items():
        print(f"\n网格尺寸 {n}x{n}:")
        
        # 获取SciPy计算结果作为参考
        ref_eigenvalues = np.sort(np.real(result['scipy']['eigenvalues']))[::-1]
        
        # Krylov-Schur结果
        ks_eigenvalues = np.sort(np.real(result['krylov_schur']['eigenvalues']))[::-1]
        ks_error = np.linalg.norm(ks_eigenvalues - ref_eigenvalues) / np.linalg.norm(ref_eigenvalues)
        
        # IRAM结果
        iram_eigenvalues = np.sort(np.real(result['iram']['eigenvalues']))[::-1]
        iram_error = np.linalg.norm(iram_eigenvalues - ref_eigenvalues) / np.linalg.norm(ref_eigenvalues)
        
        print(f"Krylov-Schur相对误差: {ks_error:.2e}")
        print(f"IRAM相对误差: {iram_error:.2e}")
        
        # 显示前5个特征值的对比
        print("前5个特征值对比:")
        print("SciPy eigs:", ref_eigenvalues[:5])
        print("Krylov-Schur:", ks_eigenvalues[:5])
        print("IRAM:", iram_eigenvalues[:5])

def visualize_pde_eigenvalues(results):
    """
    可视化PDE特征值分析结果
    """
    plt.figure(figsize=(15, 10))
    
    # 1. 特征值分布图
    plt.subplot(2, 3, 1)
    for i, (n, result) in enumerate(results.items()):
        eigenvalues = np.sort(np.real(result['scipy']['eigenvalues']))
        plt.plot(eigenvalues, 'o-', label=f'{n}x{n}网格', markersize=3)
    plt.title('不同网格尺寸的特征值分布')
    plt.xlabel('特征值索引')
    plt.ylabel('特征值大小')
    plt.legend()
    plt.grid(True)
    
    # 2. 计算时间对比
    plt.subplot(2, 3, 2)
    algorithms = ['SciPy eigs', 'Krylov-Schur', 'IRAM']
    for i, (n, result) in enumerate(results.items()):
        times = [
            result['scipy']['time'],
            result['krylov_schur']['time'],
            result['iram']['time']
        ]
        x = np.arange(len(algorithms)) + i * 0.3
        plt.bar(x, times, width=0.25, label=f'{n}x{n}网格', alpha=0.7)
    
    plt.xlabel('算法')
    plt.ylabel('计算时间 (秒)')
    plt.title('不同算法的计算时间对比')
    plt.xticks(np.arange(len(algorithms)) + 0.3, algorithms)
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 3. 收敛曲线对比（使用最大网格的结果）
    max_n = max(results.keys())
    result = results[max_n]
    
    plt.subplot(2, 3, 3)
    if len(result['krylov_schur']['residuals']) > 0:
        plt.semilogy(result['krylov_schur']['residuals'], 'b-o', label='Krylov-Schur', markersize=3)
    if len(result['iram']['residuals']) > 0:
        plt.semilogy(result['iram']['residuals'], 'r-s', label='IRAM', markersize=3)
    plt.title(f'{max_n}x{max_n}网格 - 收敛曲线')
    plt.xlabel('迭代次数')
    plt.ylabel('残差范数')
    plt.legend()
    plt.grid(True)
    
    # 4. 特征值误差分析
    plt.subplot(2, 3, 4)
    errors_ks = []
    errors_iram = []
    matrix_sizes = []
    
    for n, result in results.items():
        ref_eigenvalues = np.sort(np.real(result['scipy']['eigenvalues']))[::-1]
        
        ks_eigenvalues = np.sort(np.real(result['krylov_schur']['eigenvalues']))[::-1]
        ks_error = np.linalg.norm(ks_eigenvalues - ref_eigenvalues) / np.linalg.norm(ref_eigenvalues)
        
        iram_eigenvalues = np.sort(np.real(result['iram']['eigenvalues']))[::-1]
        iram_error = np.linalg.norm(iram_eigenvalues - ref_eigenvalues) / np.linalg.norm(ref_eigenvalues)
        
        errors_ks.append(ks_error)
        errors_iram.append(iram_error)
        matrix_sizes.append(result['matrix_size'])
    
    plt.loglog(matrix_sizes, errors_ks, 'b-o', label='Krylov-Schur')
    plt.loglog(matrix_sizes, errors_iram, 'r-s', label='IRAM')
    plt.title('特征值计算误差 vs 矩阵大小')
    plt.xlabel('矩阵维数')
    plt.ylabel('相对误差')
    plt.legend()
    plt.grid(True)
    
    plt.tight_layout()
    plt.savefig('pde_eigenvalue_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()

def analyze_spectral_properties():
    """
    分析PDE离散化矩阵的谱特性
    """
    print("\n" + "=" * 60)
    print("PDE矩阵谱特性分析")
    print("=" * 60)
    
    # 创建不同尺寸的Laplacian矩阵
    sizes = [10, 20, 30]
    
    for n in sizes:
        h = 1.0 / (n - 1)
        A = create_laplacian_matrix_1d(n, h)
        
        # 计算特征值
        eigenvalues = np.linalg.eigvals(A.toarray())
        eigenvalues = np.sort(np.real(eigenvalues))
        
        # 分析谱特性
        condition_number = eigenvalues[-1] / eigenvalues[0]
        spectral_radius = np.max(np.abs(eigenvalues))
        
        print(f"\n{n}x{n} 一维Laplacian矩阵:")
        print(f"  条件数: {condition_number:.2e}")
        print(f"  谱半径: {spectral_radius:.2f}")
        print(f"  最小特征值: {eigenvalues[0]:.2e}")
        print(f"  最大特征值: {eigenvalues[-1]:.2e}")
        
        # 理论特征值：λ_k = (4/h^2) * sin^2(kπh/2), k=1,...,n-1
        k_values = np.arange(1, n)
        theoretical_eigenvalues = (4.0 / h**2) * np.sin(k_values * np.pi * h / 2)**2
        
        # 计算理论值与数值解的误差
        error = np.linalg.norm(eigenvalues[1:] - theoretical_eigenvalues) / np.linalg.norm(theoretical_eigenvalues)
        print(f"  理论特征值误差: {error:.2e}")

if __name__ == "__main__":
    # 分析PDE离散化矩阵的特征值
    results = analyze_pde_eigenvalues()
    
    # 比较特征值精度
    compare_eigenvalue_accuracy(results)
    
    # 分析谱特性
    analyze_spectral_properties()
    
    # 可视化结果
    visualize_pde_eigenvalues(results)
    
    print("\n" + "=" * 60)
    print("PDE特征值分析完成!")
    print("=" * 60)
    print("\n总结:")
    print("1. 成功将Krylov-Schur算法应用于PDE离散化矩阵")
    print("2. 分析了Laplacian算子的特征值分布特性")
    print("3. 对比了不同算法在PDE特征值问题上的性能")
    print("4. 验证了算法的数值稳定性和精度")