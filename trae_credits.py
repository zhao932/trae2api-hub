# -*- coding: utf-8 -*-
"""由官方权益快照差分得到每日积分消耗历史。

Trae 的 SOLO 流里不返回单次 credits，但 ``ide_user_ent_usage`` 的
``usage_summary.consumed_amount`` 是官方账本的累计已用积分。每次刷新权益快照
时记下差值，就能得到“官方口径”的逐日消耗；数据落在 usage/credit-history.json。
"""
import copy
import json
import os
import threading
import time

_LOCK = threading.RLock()
_FILE_NAME = "credit-history.json"
_MAX_DAYS = 365


def _path(usage_dir):
    return os.path.join(usage_dir or "", _FILE_NAME)


def _load(usage_dir):
    try:
        with open(_path(usage_dir), encoding="utf-8") as fh:
            data = json.load(fh)
    except Exception:
        data = {}
    if not isinstance(data, dict):
        data = {}
    if not isinstance(data.get("accounts"), dict):
        data["accounts"] = {}
    data["version"] = 1
    return data


def _save(usage_dir, data):
    path = _path(usage_dir)
    if not path or not os.path.isdir(os.path.dirname(path)):
        return
    tmp = "%s.%d.%d.tmp" % (path, os.getpid(), threading.get_ident())
    try:
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(data, fh, ensure_ascii=False, indent=1)
        os.replace(tmp, path)
    except Exception:
        try:
            os.unlink(tmp)
        except Exception:
            pass


def _day(ts):
    return time.strftime("%Y-%m-%d", time.localtime(ts))


def record_snapshot(usage_dir, uid, consumed, previous_consumed=None,
                    previous_ts=0, now=None):
    """记录一次官方 consumed_amount 快照，并把增量记到当天。

    第一次见到某账号时，用本次刷新前的旧快照作为基线（若提供），这样部署后
    第一次刷新就能把上次快照以来的消耗归到今天，而不是从零重新开始。
    """
    if not uid or consumed is None:
        return None
    try:
        consumed = float(consumed)
    except (TypeError, ValueError):
        return None
    now = time.time() if now is None else float(now)
    date = _day(now)
    with _LOCK:
        data = _load(usage_dir)
        acct = data["accounts"].setdefault(str(uid), {})
        days = acct.get("days")
        if not isinstance(days, dict):
            days = acct["days"] = {}
        if "last_consumed" not in acct:
            if previous_consumed is not None:
                try:
                    acct["last_consumed"] = float(previous_consumed)
                    acct["last_ts"] = float(previous_ts or now)
                except (TypeError, ValueError):
                    acct["last_consumed"] = consumed
                    acct["last_ts"] = now
            else:
                acct["last_consumed"] = consumed
                acct["last_ts"] = now
        try:
            last = float(acct.get("last_consumed") or 0.0)
        except (TypeError, ValueError):
            last = 0.0
        if consumed > last + 1e-9:
            delta = consumed - last
            days[date] = round(float(days.get(date) or 0.0) + delta, 6)
        # 账本重置（新周期/发放增加）时只重置基线，不记负数消耗。
        acct["last_consumed"] = consumed
        acct["last_ts"] = now
        # 只保留最近 365 天
        cutoff = _day(now - (_MAX_DAYS - 1) * 86400)
        for key in list(days):
            if key < cutoff:
                days.pop(key, None)
        data["updated_at"] = now
        _save(usage_dir, data)
        return copy.deepcopy(acct)


def history(usage_dir):
    with _LOCK:
        return copy.deepcopy(_load(usage_dir))


def account_days(usage_dir, uid, now=None):
    data = history(usage_dir)
    acct = (data.get("accounts") or {}).get(str(uid)) or {}
    days = acct.get("days") if isinstance(acct.get("days"), dict) else {}
    return {str(k): float(v or 0.0) for k, v in days.items()}


def report(usage_dir, accounts, now=None):
    """生成 /accounts/credits/usage 的响应（dashboard 的官方积分消耗）。"""
    now = time.time() if now is None else float(now)
    today = _day(now)
    cutoff = _day(now - (_MAX_DAYS - 1) * 86400)
    data = history(usage_dir)
    stored = data.get("accounts") or {}
    daily_map = {}
    account_rows = []
    for item in accounts or []:
        if isinstance(item, dict):
            uid = str(item.get("uid") or "")
            nickname = str(item.get("nickname") or item.get("name") or uid)
            realm = str(item.get("realm") or "")
        else:
            uid = str(getattr(item, "uid", "") or "")
            nickname = uid
            realm = str(getattr(item, "realm", "") or "")
        acct = stored.get(uid) if isinstance(stored.get(uid), dict) else {}
        days = acct.get("days") if isinstance(acct.get("days"), dict) else {}
        clean = {}
        for date, value in days.items():
            if date < cutoff or date > today:
                continue
            try:
                num = float(value or 0.0)
            except (TypeError, ValueError):
                continue
            if num <= 0:
                continue
            clean[str(date)] = clean.get(str(date), 0.0) + num
            daily_map[str(date)] = daily_map.get(str(date), 0.0) + num
        total = round(sum(clean.values()), 2)
        peak = 0.0
        peak_date = ""
        for date, value in clean.items():
            if value > peak:
                peak, peak_date = value, date
        account_rows.append({
            "uid": uid,
            "nickname": nickname,
            "realm": realm,
            "total": total,
            "peak": round(peak, 2),
            "peak_date": peak_date,
            "ok": True,
            "error": "",
        })
    if daily_map:
        start = min(daily_map)
    else:
        start = today
    daily = []
    cur = time.mktime(time.strptime(start, "%Y-%m-%d"))
    end = time.mktime(time.strptime(today, "%Y-%m-%d"))
    guard = 0
    while cur <= end + 1 and guard < 370:
        date = time.strftime("%Y-%m-%d", time.localtime(cur))
        daily.append({"date": date,
                      "value": round(float(daily_map.get(date) or 0.0), 2)})
        cur += 86400
        guard += 1
    total = round(sum(x["value"] for x in daily), 2)
    peak = 0.0
    peak_date = ""
    for row in daily:
        if row["value"] > peak:
            peak, peak_date = row["value"], row["date"]
    return {
        "ok": True,
        "total": total,
        "peak": round(peak, 2),
        "peak_date": peak_date,
        "daily": daily,
        "days": daily,
        "accounts": account_rows,
        "source": "entitlement_consumed_delta",
    }
