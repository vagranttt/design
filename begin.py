import numpy as np
from scipy.linalg import schur, rsf2csf
import matplotlib.pyplot as plt
import time

def krylov_schur_expansion(A, U, S, k, m):
    """
    对应 Stewart 论文中的 Algorithm 3.1 
    A: 目标矩阵
    U: 包含基向量的矩阵 (n x (m+1))
    S: 包含 Rayleigh 商的矩阵 (m x m)
    k: 当前阶数
    m: 目标扩张阶数
    """
    for j in range(k, m):
        # 1. 矩阵-向量乘法 (v = A * u_j) 
        v = A @ U[:, j]
        
        # 2. 正交化 (Gram-Schmidt) 
        # 计算 w = U^H * v
        w = U[:, :j+1].T.conj() @ v
        # 减去投影部分以保持正交性
        v = v - U[:, :j+1] @ w
        
        # 3. 归一化 
        nu = np.linalg.norm(v)
        if nu < 1e-14:  # 处理线性相关情况
            # 生成随机向量并重新正交化
            v = np.random.randn(len(v))
            for i in range(j+1):
                proj = U[:, i].T @ v
                v = v - proj * U[:, i]
            nu = np.linalg.norm(v)
            if nu < 1e-14:
                raise ValueError("无法生成线性无关的基向量")
        
        U[:, j+1] = v / nu
        
        # 4. 更新 Rayleigh 商矩阵 S 
        # S 的结构详见论文图 (3.2)
        S[:j+1, j] = w
        S[j+1, j] = nu
        
    return U, S

def reorder_schur_form(S, k, which='LM'):
    """
    重排 Schur 形式，将感兴趣的特征值移到前面
    对应 Stewart 论文中的特征值重排序策略
    """
    # 计算 S 的特征值
    eigenvalues, _ = np.linalg.eig(S[:k, :k])
    
    # 根据选择标准排序
    if which == 'LM':  # 最大模
        order = np.argsort(np.abs(eigenvalues))[::-1]
    elif which == 'LR':  # 最大实部
        order = np.argsort(np.real(eigenvalues))[::-1]
    elif which == 'SR':  # 最小实部
        order = np.argsort(np.real(eigenvalues))
    else:
        order = np.arange(len(eigenvalues))
    
    return eigenvalues[order], order

def deflate_converged_pairs(A, U, S, converged_indices, tol=1e-10):
    """
    特征向量通缩机制
    将已收敛的特征对从活动子空间中移除
    """
    k = S.shape[0] - 1  # S 的形状是 (m+1, m)
    active_indices = [i for i in range(k) if i not in converged_indices]
    
    if len(active_indices) == 0:
        return U, S, converged_indices
    
    # 重新组织基向量和 Rayleigh 商矩阵
    Q = np.eye(k)[:, active_indices]
    U_new = U[:, :k] @ Q
    S_new = Q.T @ S[:k, :k] @ Q
    
    # 更新 U 和 S
    U[:, :len(active_indices)] = U_new
    S[:len(active_indices), :len(active_indices)] = S_new
    
    return U, S, converged_indices

def check_convergence(A, U, S, k, tol=1e-10):
    """
    检查特征对的收敛性
    返回已收敛的特征对索引
    """
    eigenvalues, eigenvectors = np.linalg.eig(S[:k, :k])
    converged_indices = []
    
    for i in range(k):
        # 计算残差
        theta = eigenvalues[i]
        y = eigenvectors[:, i]
        r = A @ (U[:, :k] @ y) - theta * (U[:, :k] @ y)
        residual_norm = np.linalg.norm(r)
        
        if residual_norm < tol:
            converged_indices.append(i)
    
    return converged_indices

def krylov_schur_restart(A, U, S, k, m, max_iter=100, tol=1e-10, which='LM'):
    """
    Krylov-Schur 重启算法
    对应 Stewart 论文中的 Algorithm 3.2
    """
    n = A.shape[0]
    residuals = []
    converged_pairs = []
    
    for iteration in range(max_iter):
        # 1. 扩张阶段
        U, S = krylov_schur_expansion(A, U, S, k, m)
        
        # 2. 计算 Ritz 对
        eigenvalues, order = reorder_schur_form(S, m, which)
        
        # 3. 检查收敛性
        converged_indices = check_convergence(A, U, S, m, tol)
        
        # 4. 通缩已收敛的特征对
        if converged_indices:
            U, S, _ = deflate_converged_pairs(A, U, S, converged_indices, tol)
            k = len([i for i in range(m) if i not in converged_indices])
            converged_pairs.extend(converged_indices)
        
        # 5. 计算残差用于监控
        theta = eigenvalues[0]  # 第一个 Ritz 值
        y = np.eye(m)[:, 0]     # 对应的 Ritz 向量系数
        r = A @ (U[:, :m] @ y) - theta * (U[:, :m] @ y)
        residual_norm = np.linalg.norm(r)
        residuals.append(residual_norm)
        
        print(f"迭代 {iteration}: 残差 = {residual_norm:.2e}, 已收敛特征对: {len(converged_pairs)}")
        
        if len(converged_pairs) >= m or residual_norm < tol:
            print("收敛达到要求精度")
            break
        
        # 6. 重启阶段
        # 保留前 k 个 Ritz 向量
        Q = np.eye(m)[:, order[:k]]
        U_new = U[:, :m] @ Q
        S_new = Q.T @ S[:m, :m] @ Q
        
        # 更新 U 和 S
        U[:, :k] = U_new
        S[:k, :k] = S_new
        
    return U, S, eigenvalues, residuals, converged_pairs

def implicit_restart_arnoldi(A, v0, m, k, max_iter=100, tol=1e-10, which='LM'):
    """
    传统隐式重启 Arnoldi 方法 (IRAM)
    对应 Sorensen 的经典算法
    """
    n = A.shape[0]
    
    # 初始化 Arnoldi 分解
    V = np.zeros((n, m + 1))
    H = np.zeros((m + 1, m))
    
    # 初始向量
    V[:, 0] = v0 / np.linalg.norm(v0)
    
    residuals = []
    
    for iteration in range(max_iter):
        # Arnoldi 过程
        for j in range(m):
            w = A @ V[:, j]
            
            # 正交化
            for i in range(j + 1):
                H[i, j] = V[:, i].T @ w
                w = w - H[i, j] * V[:, i]
            
            H[j + 1, j] = np.linalg.norm(w)
            if H[j + 1, j] > 1e-14:
                V[:, j + 1] = w / H[j + 1, j]
            else:
                break
        
        # 计算 Ritz 值
        H_m = H[:m, :m]
        eigenvalues, eigenvectors = np.linalg.eig(H_m)
        
        # 根据选择标准排序
        if which == 'LM':
            order = np.argsort(np.abs(eigenvalues))[::-1]
        elif which == 'LR':
            order = np.argsort(np.real(eigenvalues))[::-1]
        else:
            order = np.argsort(np.real(eigenvalues))
        
        eigenvalues = eigenvalues[order]
        
        # 计算残差
        theta = eigenvalues[0]
        y = eigenvectors[:, order[0]]
        r = A @ (V[:, :m] @ y) - theta * (V[:, :m] @ y)
        residual_norm = np.linalg.norm(r)
        residuals.append(residual_norm)
        
        print(f"IRAM 迭代 {iteration}: 残差 = {residual_norm:.2e}")
        
        if residual_norm < tol:
            break
        
        # 隐式重启
        # 使用多项式滤波器选择要保留的 Ritz 向量
        Q = np.eye(m)[:, order[:k]]
        V_new = V[:, :m] @ Q
        
        # 重新正交化
        for i in range(k):
            if i > 0:
                for j in range(i):
                    proj = V_new[:, j].T @ V_new[:, i]
                    V_new[:, i] = V_new[:, i] - proj * V_new[:, j]
            V_new[:, i] = V_new[:, i] / np.linalg.norm(V_new[:, i])
        
        V[:, :k] = V_new
        
    return eigenvalues, residuals

def create_test_matrices():
    """创建测试矩阵库"""
    matrices = {}
    
    # 使用较小的矩阵尺寸以提高数值稳定性
    n = 50
    
    # 1. 随机矩阵
    matrices['random'] = np.random.randn(n, n)
    
    # 2. Hilbert 矩阵 (病态矩阵)
    matrices['hilbert'] = np.array([[1.0/(i+j+1) for j in range(n)] for i in range(n)])
    
    # 3. 对角占优矩阵
    diag_dominant = np.random.randn(n, n)
    for i in range(n):
        diag_dominant[i, i] = np.sum(np.abs(diag_dominant[i, :])) + 1
    matrices['diag_dominant'] = diag_dominant
    
    # 4. 对称矩阵
    symmetric = np.random.randn(n, n)
    symmetric = (symmetric + symmetric.T) / 2
    matrices['symmetric'] = symmetric
    
    return matrices

def compare_algorithms():
    """比较 Krylov-Schur 和传统方法"""
    matrices = create_test_matrices()
    
    results = {}
    
    for name, A in matrices.items():
        print(f"\n测试矩阵: {name}")
        
        n = A.shape[0]
        m = 20  # 最大子空间维数
        k = 10  # 重启后保留的维数
        
        # 相同的初始向量
        v0 = np.random.randn(n)
        v0 = v0 / np.linalg.norm(v0)
        
        # Krylov-Schur 算法
        U = np.zeros((n, m + 1))
        S = np.zeros((m + 1, m))
        U[:, 0] = v0.copy()
        
        start_time = time.time()
        U_ks, S_ks, eigenvalues_ks, residuals_ks, converged_pairs = krylov_schur_restart(
            A, U, S, k, m, max_iter=50, tol=1e-8
        )
        ks_time = time.time() - start_time
        
        # IRAM 算法
        start_time = time.time()
        eigenvalues_iram, residuals_iram = implicit_restart_arnoldi(
            A, v0, m, k, max_iter=50, tol=1e-8
        )
        iram_time = time.time() - start_time
        
        results[name] = {
            'krylov_schur': {
                'eigenvalues': eigenvalues_ks,
                'residuals': residuals_ks,
                'iterations': len(residuals_ks),
                'time': ks_time,
                'converged_pairs': len(converged_pairs)
            },
            'iram': {
                'eigenvalues': eigenvalues_iram,
                'residuals': residuals_iram,
                'iterations': len(residuals_iram),
                'time': iram_time
            }
        }
        
        print(f"Krylov-Schur: {len(residuals_ks)} 次迭代, {ks_time:.4f} 秒")
        print(f"IRAM: {len(residuals_iram)} 次迭代, {iram_time:.4f} 秒")
    
    return results

# --- 主程序 ---
if __name__ == "__main__":
    # 测试两种算法
    results = compare_algorithms()
    
    # 可视化结果
    plt.figure(figsize=(15, 10))
    
    for i, (name, result) in enumerate(results.items()):
        # 收敛曲线对比
        plt.subplot(2, 4, i*2+1)
        residuals_ks = result['krylov_schur']['residuals']
        residuals_iram = result['iram']['residuals']
        
        plt.semilogy(residuals_ks, 'b-o', markersize=3, label='Krylov-Schur')
        plt.semilogy(residuals_iram, 'r-s', markersize=3, label='IRAM')
        plt.title(f'{name} 矩阵 - 收敛曲线对比')
        plt.xlabel('迭代次数')
        plt.ylabel('残差范数')
        plt.legend()
        plt.grid(True)
        
        # 性能对比
        plt.subplot(2, 4, i*2+2)
        algorithms = ['Krylov-Schur', 'IRAM']
        times = [result['krylov_schur']['time'], result['iram']['time']]
        iterations = [result['krylov_schur']['iterations'], result['iram']['iterations']]
        
        x = np.arange(len(algorithms))
        width = 0.35
        
        fig, ax1 = plt.subplots(figsize=(8, 6))
        ax2 = ax1.twinx()
        
        bars1 = ax1.bar(x - width/2, times, width, label='计算时间 (秒)', color='lightblue')
        bars2 = ax2.bar(x + width/2, iterations, width, label='迭代次数', color='lightcoral')
        
        ax1.set_xlabel('算法')
        ax1.set_ylabel('计算时间 (秒)')
        ax2.set_ylabel('迭代次数')
        ax1.set_title(f'{name} 矩阵 - 性能对比')
        ax1.set_xticks(x)
        ax1.set_xticklabels(algorithms)
        
        # 添加数值标签
        for bar in bars1:
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.3f}', ha='center', va='bottom')
        
        for bar in bars2:
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height}', ha='center', va='bottom')
        
        ax1.legend(loc='upper left')
        ax2.legend(loc='upper right')
        plt.tight_layout()
        plt.savefig(f'performance_{name}.png', dpi=300, bbox_inches='tight')
    
    plt.tight_layout()
    plt.savefig('algorithm_comparison.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # 输出详细结果
    print("\n" + "="*60)
    print("算法性能对比总结")
    print("="*60)
    
    for name, result in results.items():
        print(f"\n{name} 矩阵:")
        print(f"  Krylov-Schur - 迭代: {result['krylov_schur']['iterations']}, "
              f"时间: {result['krylov_schur']['time']:.4f}s, "
              f"收敛特征对: {result['krylov_schur']['converged_pairs']}")
        print(f"  IRAM         - 迭代: {result['iram']['iterations']}, "
              f"时间: {result['iram']['time']:.4f}s")
        
        # 计算加速比
        speedup = result['iram']['time'] / result['krylov_schur']['time']
        print(f"  加速比: {speedup:.2f}x")
    
    print("\n算法实现完成！")