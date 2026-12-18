// 协作成员在浏览器里看到的界面：登录 → 标注（只有分给自己的图）
import { useCallback, useEffect, useState } from "react";
import { Alert, App, Button, Checkbox, Form, Input, Result, Segmented, Spin, Tag, Tooltip } from "antd";
import { LockOutlined, LogoutOutlined, UserOutlined } from "@ant-design/icons";
import { api, errText, MemberStats, ROLE_NAMES, ShareEvent, taskName, Whoami } from "./api";
import { useApp } from "./store";
import { clearToken, connectLive, disconnectLive, getToken, listen, onAuthLost, setToken } from "./transport";
import Annotate from "./pages/Annotate";
import Review from "./pages/Review";
import { t } from "./i18n";
import { AppBrand } from "./components/AppBrand";

type Phase = "loading" | "login" | "app" | "closed";

export default function RemoteApp() {
  const { message } = App.useApp();
  const project = useApp((s) => s.project);
  const setProject = useApp((s) => s.setProject);
  const setPage = useApp((s) => s.setPage);
  const page = useApp((s) => s.page);
  const team = useApp((s) => s.team);
  const setTeam = useApp((s) => s.setTeam);
  const [phase, setPhase] = useState<Phase>("loading");
  const [info, setInfo] = useState<{ project: string; hostName: string } | null>(null);
  const [busy, setBusy] = useState(false);
  const [live, setLive] = useState("connected");
  const [today, setToday] = useState<MemberStats | null>(null);

  const enter = useCallback(
    async (who: Whoami) => {
      setTeam({ remote: true, me: who.member, options: who.options });
      const p = await api.currentProject();
      if (p) setProject(p);
      // 审核员默认进审核页，标注员只有标注页
      setPage(who.member.role === "reviewer" ? "review" : "annotate");
      connectLive();
      setPhase("app");
    },
    [setTeam, setProject, setPage],
  );

  const logout = useCallback(
    (why?: string) => {
      fetch("api/logout", { method: "POST", headers: { Authorization: `Bearer ${getToken()}` } }).catch(() => {});
      clearToken();
      disconnectLive();
      setTeam({ me: null });
      setProject(null);
      setPhase("login");
      if (why) message.warning(why);
    },
    [message, setTeam, setProject],
  );

  // 打开页面：取项目名；有令牌就直接进
  useEffect(() => {
    api
      .shareInfo()
      .then((i) => {
        setInfo(i);
        document.title = t("{project} · 咪哆标注 协作", { project: i.project });
      })
      .catch(() => {});
    onAuthLost(() => logout(t("登录已失效，请重新登录")));
    if (!getToken()) {
      setPhase("login");
      return;
    }
    api
      .whoami()
      .then(enter)
      .catch(() => {
        clearToken();
        setPhase("login");
      });
    return () => onAuthLost(null);
  }, [enter, logout]);

  // 实时事件：被踢下线、协作结束、选项变化
  useEffect(() => {
    if (phase !== "app") return;
    const subs = [
      listen<ShareEvent>("share-event", (e) => {
        const ev = e.payload;
        if (ev.kind === "kick" && ev.memberId === team.me?.id) logout(t("发起人把你的账号停用或改了密码，请重新登录"));
        else if (ev.kind === "closed") {
          disconnectLive();
          setPhase("closed");
        } else if (ev.kind === "options")
          setTeam({
            options: {
              allowAi: ev.allowAi ?? team.options.allowAi,
              watermark: ev.watermark ?? team.options.watermark,
              membersEditLabels: ev.membersEditLabels ?? team.options.membersEditLabels,
            },
          });
      }),
      listen<string>("live-status", (e) => setLive(e.payload)),
    ];
    return () => {
      subs.forEach((p) => p.then((un) => un()));
    };
  }, [phase, team.me?.id, team.options, logout, setTeam]);

  // 我今天的进度，每分钟刷新
  useEffect(() => {
    if (phase !== "app") return;
    const load = () =>
      api
        .myStats()
        .then((s) => setToday(s.today))
        .catch(() => {});
    load();
    const timer = window.setInterval(load, 60000);
    return () => window.clearInterval(timer);
  }, [phase]);

  const submit = async (v: { name: string; password: string; remember: boolean }) => {
    setBusy(true);
    try {
      const r = await api.login(v.name, v.password);
      setToken(r.token, v.remember);
      await enter(r);
    } catch (e) {
      message.error(errText(e));
    } finally {
      setBusy(false);
    }
  };

  if (phase === "loading") {
    return (
      <div className="remote-center">
        <Spin />
      </div>
    );
  }

  if (phase === "closed") {
    return (
      <div className="remote-center">
        <Result
          status="info"
          title={t("发起人已经停止了协作")}
          subTitle={t("你的标注都已经保存在发起人那里。发起人重新开启后，刷新这个页面就能继续。")}
          extra={<Button onClick={() => window.location.reload()}>{t("刷新")}</Button>}
        />
      </div>
    );
  }

  if (phase === "login") {
    return (
      <div className="remote-center">
        <div className="remote-login">
          <AppBrand collaboration={t("协作")} />
          <div className="muted" style={{ marginBottom: 20 }}>
            {info ? (
              t("项目「{project}」· 发起人 {host}", { project: info.project, host: info.hostName })
            ) : (
              t("连接发起人的 咪哆标注…")
            )}
          </div>
          <Form layout="vertical" onFinish={submit} initialValues={{ remember: true }}>
            <Form.Item name="name" label={t("名字")} rules={[{ required: true, message: t("请填名字") }]}>
              <Input prefix={<UserOutlined />} placeholder={t("发起人给你设的名字")} autoFocus />
            </Form.Item>
            <Form.Item name="password" label={t("密码")} rules={[{ required: true, message: t("请填密码") }]}>
              <Input.Password prefix={<LockOutlined />} />
            </Form.Item>
            <Form.Item name="remember" valuePropName="checked">
              <Checkbox>{t("记住登录（自己的电脑才勾）")}</Checkbox>
            </Form.Item>
            <Button type="primary" htmlType="submit" block loading={busy}>
              {t("登录")}
            </Button>
          </Form>
          <div className="dim" style={{ fontSize: 12, marginTop: 16 }}>
            {t("没有账号或忘了密码，请联系发起人在 咪哆标注 的「协作」页添加或重设。")}
          </div>
        </div>
      </div>
    );
  }

  const me = team.me;
  const reviewer = me?.role === "reviewer";
  const showReview = reviewer && page === "review";
  // 数字要加粗，先整句翻译再从 {n} 处分开
  const submittedText = t("今天提交 {n} 张").split("{n}");
  return (
    <div className="app remote">
      <header className="top">
        <AppBrand collaboration={t("协作")} />
        <div className="crumb">
          {project?.name} <span className="dim">· {project ? taskName(project.task) : ""}</span>
        </div>
        {reviewer && (
          <Segmented
            size="small"
            style={{ marginLeft: 16 }}
            value={showReview ? "review" : "annotate"}
            onChange={(v) => setPage(v as "review" | "annotate")}
            options={[
              { label: t("审核"), value: "review" },
              { label: t("标注"), value: "annotate" },
            ]}
          />
        )}
        <div className="spacer" />
        {live !== "connected" && (
          <Tag color="warning" style={{ marginRight: 8 }}>
            {t("实时连接断开，正在重连…")}
          </Tag>
        )}
        {today && (
          <Tooltip title={t("分给我 {assigned} 张 · 今天被通过 {passed}、被打回 {rejected}", {
            assigned: me?.assigned ?? today.assigned,
            passed: today.passed,
            rejected: today.rejected,
          })}>
            <span className="muted" style={{ fontSize: 12, marginRight: 12 }}>
              {submittedText[0]}
              <b>{today.submitted}</b>
              {submittedText[1]}
            </span>
          </Tooltip>
        )}
        <span style={{ marginRight: 12, fontSize: 13 }}>
          {me?.name} <span className="dim">· {me ? ROLE_NAMES[me.role] : ""}</span>
        </span>
        <Button size="small" icon={<LogoutOutlined />} onClick={() => logout()}>
          {t("退出")}
        </Button>
      </header>
      <main className="remote-main">
        {project ? (
          showReview ? (
            <Review project={project} />
          ) : (
            <Annotate project={project} />
          )
        ) : (
          <Alert type="warning" showIcon message={t("读取项目失败，请刷新页面")} style={{ margin: 24 }} />
        )}
      </main>
    </div>
  );
}
