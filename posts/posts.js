/**
 * LatentLab Research Blog Post Registry
 * -------------------------------------
 * How to publish a new blog post (e.g., Post #02 RL):
 *   1. Edit `posts/rl-blog-template.html` (or copy it to `posts/<your-slug>.html`).
 *   2. Update the entry below (or add a new object at the top of the array):
 *      - Set `status: "published"`
 *      - Set `href: "posts/<your-slug>.html"`
 *      - Fill in `dateZh`, `dateEn`, `readMin`, `titleZh`, `titleEn`, `summaryZh`, `summaryEn`, and optional `cover` / `kpis`.
 *   3. Refresh `index.html` — the homepage featured card, category filters, and post feed update automatically.
 */
window.LATENTLAB_BLOG_CONFIG = {
  categories: [
    { id: "all", labelZh: "全部文章", labelEn: "All Posts" },
    { id: "jepa", labelZh: "World Models & JEPA", labelEn: "World Models & JEPA" },
    { id: "rl", labelZh: "Reinforcement Learning", labelEn: "Reinforcement Learning" }
  ],
  /**
   * Legacy section anchors from the original single-page JEPA blog.
   * Visiting `LatentLab/#anti-collapse` automatically redirects to `posts/why-jepa-what-jepa.html#anti-collapse`.
   */
  legacyAnchors: {
    target: "posts/why-jepa-what-jepa.html",
    hashes: [
      "#overview",
      "#intro",
      "#why-jepa",
      "#where-gains",
      "#anti-collapse",
      "#three-stage",
      "#deep-analysis",
      "#settings-cookbook",
      "#scaling-todos",
      "#applications",
      "#takeaways",
      "#ack",
      "#cite",
      "#sec-fulltable",
      "#fig-ranking",
      "#fig-gains",
      "#fig-collapse",
      "#fig-3stage"
    ]
  }
};

window.LATENTLAB_POSTS = [
  {
    id: "why-jepa-what-jepa",
    number: "01",
    status: "published",
    featured: true,
    href: "posts/why-jepa-what-jepa.html",
    dateZh: "2026 年 12 月 21 日",
    dateEn: "Dec 21, 2026",
    readMin: 18,
    category: "jepa",
    categoryLabelZh: "World Models & JEPA",
    categoryLabelEn: "World Models & JEPA",
    tagsZh: ["JEPA", "防坍缩消融", "512× 并行规划", "评测基准"],
    tagsEn: ["JEPA", "Anti-Collapse", "512× Planning", "Benchmark"],
    titleZh: "Why JEPA, What JEPA：JEPA 到底适合干嘛，以及怎么把它训稳",
    titleEn: "Why JEPA, What JEPA: Probing the Niche and Training Recipe of Latent World Models",
    summaryZh:
      "我们开源了 LatentLab：用 Toy 做训练期快速体检，Simple 做标准测试，Hard 留给社区一起挑战。在同等预算下系统对比 15 种防坍缩算子、1.03B DiT、VLM+JEV 与 512 并发潜空间规划，把「为什么用 JEPA」和「JEPA 怎么训不崩」讲清楚。",
    summaryEn:
      "We release LatentLab: separating Toy training probes, Simple closed-loop tests, and Hard community frontiers. Under matched budgets, we benchmark 15 anti-collapse regularizers, 1.03B DiT, VLM+JEV, and 512-world latent planning to clarify Why JEPA and What JEPA.",
    cover: {
      type: "video",
      src: "assets/latentlab_10s_hero.mp4",
      poster: "assets/fig_0_nxn_grid_hero.png",
      badgeZh: "交互式长文 · 含 10s 实机演进 & 沙盒",
      badgeEn: "Interactive Essay · 10s Motion Demo & Sandbox"
    },
    kpis: [
      {
        value: "53.8 ms",
        tone: "blue",
        labelZh: "512 并发世界单步规划（比 1B DiT 快 44×）",
        labelEn: "512-world step (44× faster than 1B DiT)"
      },
      {
        value: "43.4 → 63.9",
        tone: "green",
        labelZh: "Qwen3.5-2B + JEV 规划头综合提升",
        labelEn: "Qwen3.5-2B + JEV overall score gain"
      },
      {
        value: "15 Methods",
        tone: "terra",
        labelZh: "同等预算防坍缩消融 & Ctrl-Var 诊断",
        labelEn: "Matched-budget anti-collapse & Ctrl-Var"
      }
    ]
  },
  {
    id: "rl-series-02",
    number: "02",
    status: "drafting",
    featured: false,
    href: null,
    dateZh: "撰写中 · 敬请期待",
    dateEn: "Drafting · Coming Soon",
    readMin: null,
    category: "rl",
    categoryLabelZh: "Reinforcement Learning",
    categoryLabelEn: "Reinforcement Learning",
    tagsZh: ["RL", "策略优化", "潜空间探索", "Coming Soon"],
    tagsEn: ["RL", "Policy Optimization", "Latent Exploration", "Coming Soon"],
    titleZh: "RL 研究博客（第 02 篇）：即将发布",
    titleEn: "Reinforcement Learning Post #02: Coming Soon",
    summaryZh:
      "LatentLab 第二篇深度研究博客正在撰写中，将围绕强化学习（RL）的系统实验、算法边界与稳定训练配方展开，发布后同步提供单文件复现代码与交互式实验可视化。",
    summaryEn:
      "Our second LatentLab deep-dive is currently being drafted, focusing on Reinforcement Learning (RL) empirical trade-offs, algorithmic failure modes, and reproducible training recipes with single-file scripts.",
    kpis: []
  }
];
