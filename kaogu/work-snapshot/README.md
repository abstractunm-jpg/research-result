# work 目录完整快照

源目录为 `/home/ctq/下载/work`。快照采集于北京时间 2026-12-10 20:55:22，保存了 11,735 个文件、365 个目录和 1 个符号链接。原始文件共 6.19 GiB，16 个分包共 4.48 GiB。分包保留文件内容、相对目录、权限和符号链接。

[GitHub Release](https://github.com/abstractunm-jpg/research-result/releases/tag/kaogu-work-snapshot-2026-12-10) · [文件清单](https://github.com/abstractunm-jpg/research-result/releases/download/kaogu-work-snapshot-2026-12-10/WORK-SNAPSHOT.json) · [逐文件 SHA-256](https://github.com/abstractunm-jpg/research-result/releases/download/kaogu-work-snapshot-2026-12-10/WORK-FILES.sha256) · [分包 SHA-256](WORK-ARCHIVES.sha256)

## 分包

| 文件 | 大小 |
| --- | ---: |
| [work-00-tree.tar.zst](https://github.com/abstractunm-jpg/research-result/releases/download/kaogu-work-snapshot-2026-12-10/work-00-tree.tar.zst) | 9.2 KiB |
| [work-01.tar.zst](https://github.com/abstractunm-jpg/research-result/releases/download/kaogu-work-snapshot-2026-12-10/work-01.tar.zst) | 377.9 MiB |
| [work-02.tar.zst](https://github.com/abstractunm-jpg/research-result/releases/download/kaogu-work-snapshot-2026-12-10/work-02.tar.zst) | 407.1 MiB |
| [work-03.tar.zst](https://github.com/abstractunm-jpg/research-result/releases/download/kaogu-work-snapshot-2026-12-10/work-03.tar.zst) | 404.8 MiB |
| [work-04.tar.zst](https://github.com/abstractunm-jpg/research-result/releases/download/kaogu-work-snapshot-2026-12-10/work-04.tar.zst) | 127.3 MiB |
| [work-05.tar.zst](https://github.com/abstractunm-jpg/research-result/releases/download/kaogu-work-snapshot-2026-12-10/work-05.tar.zst) | 406.7 MiB |
| [work-06.tar.zst](https://github.com/abstractunm-jpg/research-result/releases/download/kaogu-work-snapshot-2026-12-10/work-06.tar.zst) | 248.9 MiB |
| [work-07.tar.zst](https://github.com/abstractunm-jpg/research-result/releases/download/kaogu-work-snapshot-2026-12-10/work-07.tar.zst) | 146.6 MiB |
| [work-08.tar.zst](https://github.com/abstractunm-jpg/research-result/releases/download/kaogu-work-snapshot-2026-12-10/work-08.tar.zst) | 273.8 MiB |
| [work-09.tar.zst](https://github.com/abstractunm-jpg/research-result/releases/download/kaogu-work-snapshot-2026-12-10/work-09.tar.zst) | 234.9 MiB |
| [work-10.tar.zst](https://github.com/abstractunm-jpg/research-result/releases/download/kaogu-work-snapshot-2026-12-10/work-10.tar.zst) | 474.3 MiB |
| [work-11.tar.zst](https://github.com/abstractunm-jpg/research-result/releases/download/kaogu-work-snapshot-2026-12-10/work-11.tar.zst) | 474.1 MiB |
| [work-12.tar.zst](https://github.com/abstractunm-jpg/research-result/releases/download/kaogu-work-snapshot-2026-12-10/work-12.tar.zst) | 473.8 MiB |
| [work-13.tar.zst](https://github.com/abstractunm-jpg/research-result/releases/download/kaogu-work-snapshot-2026-12-10/work-13.tar.zst) | 301.3 MiB |
| [work-14.tar.zst](https://github.com/abstractunm-jpg/research-result/releases/download/kaogu-work-snapshot-2026-12-10/work-14.tar.zst) | 177.0 MiB |
| [work-15.tar.zst](https://github.com/abstractunm-jpg/research-result/releases/download/kaogu-work-snapshot-2026-12-10/work-15.tar.zst) | 62.3 MiB |

## 下载、恢复与校验

在 Linux 上从任意目录运行以下命令。需要 GitHub CLI、GNU tar、zstd 和 sha256sum。恢复后的目录为 `work-restore/work/`。

```bash
mkdir -p work-downloads work-restore
gh release download kaogu-work-snapshot-2026-12-10 \
  -R abstractunm-jpg/research-result \
  --pattern '*.tar.zst' --pattern 'WORK-*.sha256' --dir work-downloads

(cd work-downloads && sha256sum -c WORK-ARCHIVES.sha256)

for volume in work-downloads/work-[0-9][0-9].tar.zst; do
  tar --zstd --no-same-owner -xf "$volume" -C work-restore
done
tar --zstd --no-same-owner -xf work-downloads/work-00-tree.tar.zst -C work-restore

(cd work-restore && sha256sum -c ../work-downloads/WORK-FILES.sha256)
```

原径向 COLMAP 的 `images` 保留源目录里的绝对符号链接，指向目录外的原片。如果在另一台机器恢复，可以从已有的数据 Release 取得原片，再更新链接目标。[原片与训练数据下载](https://github.com/abstractunm-jpg/research-result/releases/tag/kaogu-dataset-2026-12-10)
