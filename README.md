# Gemini Neko Desktop Pet & Antigravity Suite

面向 **Antigravity + `dsh-pet` 独立透明浮窗** 打造的 **Gemini 紫蓝发异色瞳猫娘** 完整桌宠与主题套装：包含 24 个 640×360 24fps VP9-Alpha 透明动画、Q 版三视图与 19 套透明姿态精灵（含 8 帧连续走跑步态）、一键抠像/归一化/压制管线、Antigravity 生命周期 Hook 状态联动插件，以及配套深/浅双色星空主题插件。

## 效果预览

### Q 版三视图参考
![Gemini Neko 三视图](character/gemini-neko-character.png)

### 核心交互与工作状态（深色星夜实机解码）
![核心状态预览](character/preview-dark-contact.png)

### 日常玩耍、吃喝与撞击动效
![日常玩耍预览](character/preview-extra-contact.png)

### 8 帧连续走跑步态
![8 帧走跑预览](character/preview-walk-8f.png)

## 仓库结构

```text
gemini-neko-pet/
├── character/                         # Q 版三视图、绿幕首尾帧锚点、4 张姿态表、19 个透明 PNG 精灵与预览图
├── pack/                              # dsh-pet 角色包成品（可直接安装到 ~/.dsh/dsh-pet/pet/）
│   ├── gemini-neko-config.json        # 角色配置（450px、无余额菜单、完整 24 动作与权重）
│   ├── gemini-neko-avatar.png         # 512x512 头像
│   ├── gemini-neko-character.png      # 16:9 三视图参考图
│   └── gemini-neko-animation/*.webm   # 24 个 640x360 24fps VP9-Alpha 透明动画
├── prompts/                           # 10 秒常规/工作态与睡觉三段接力 AI 视频绿幕提示词
├── scripts/                           # 渲染、抠像、归一化、压制、透明校验与一键安装脚本
├── antigravity-plugins/               # 配套 Antigravity 插件
│   ├── gemini-neko-theme/             # Gemini Neko 深/浅色星空主题（含主页/对话态分状态背景）
│   └── gemini-neko-pet-bridge/        # Antigravity 生命周期 Hook → dsh-pet 工作状态联动桥接
├── runtime/                           # dsh-pet 独立运行依赖清单（package.json）
├── docs/dsh-pet-study.md              # dsh-pet 架构与素材工程管线笔记
└── start-gemini-neko.bat              # Windows 一键启动独立桌宠脚本
```

## 快速部署（Windows）

### 1. 安装 `dsh-pet` 独立运行时与角色包

```powershell
# 1) 安装 dsh-pet 运行时（需 Node.js >= 22.12）
npm install --prefix .\runtime --legacy-peer-deps

# 2) 安装 Gemini 猫娘角色包到 ~/.dsh/dsh-pet/pet/
python scripts/sync_pack.py --install

# 3) 启动桌面悬浮宠
.\start-gemini-neko.bat
```

> 如需隐藏内置蓝发女仆只保留 Gemini 猫娘，可在 `C:\Users\<用户名>\.dsh\dsh-pet\main-config.jsonc` 中将 `main` 的 `display` 设为 `"none"`，或在桌宠右键菜单 / 系统托盘中切换。

### 2. 安装 Antigravity 主题与状态联动插件

将 `antigravity-plugins/` 下的两个目录复制到 `C:\Users\<用户名>\.gemini\config\plugins\`：
- `gemini-neko-theme`：在 Antigravity 插件管理中对 **Gemini Neko** 点击 **Apply**；
- `gemini-neko-pet-bridge`：启用后，Antigravity 在思考、读/写/改代码、跑命令、等待提问、完成与报错时会自动驱动桌上的 Gemini 猫娘切换对应动画与气泡。

### 3. 本地重新渲染或扩展新动作

- 使用内置 2.5D 精灵渲染引擎重制动画（需 FFmpeg 放进 `.tools/ffmpeg/bin/` 或加入 `PATH`）：
  ```powershell
  python scripts/render_chibi_anims.py
  python scripts/render_extra_anims.py
  python scripts/check_alpha.py
  python scripts/sync_pack.py --install --reload
  ```
- 使用外部 AI 视频工具（绿幕 `.mp4` 放入 `video/`）升级单个动作：
  ```powershell
  python scripts/chroma_step02.py
  python scripts/normalize_step03.py
  python scripts/encode_step04.py
  python scripts/sync_pack.py --install --reload
  ```

## 致谢与声明

- 桌宠运行框架与素材规范基于开源项目 **[PC2005-cloud/dsh-pet](https://github.com/PC2005-cloud/dsh-pet)**（MIT 协议），特此致谢并附上原作者仓库地址。
