"""UML class diagram spec for 'designing the architecture for an app with 2 users': enterprise-pattern overkill. Usage: python3 gen_uml.py out.json"""
import json, math, random, sys
R = random.Random(21); TW = 250; WORLD_W, WORLD_H = 2100, 3000
C = {  # id: (title, [attrs (vis,name,type)], [methods]) -- every class exists to serve two hardcoded users
 "user": ("User", [("-", "id", "UUID"), ("-", "name", "String"), ("-", "role", "Role")], [("+", "getId()", "UUID")]),
 "abs_user": ("«abstract» AbstractUser", [("#", "createdAt", "Instant")], [("+", "validate()", "void"), ("#", "hydrate()", "void")]),
 "ifactory": ("«interface» UserFactory", [], [("+", "create()", "User"), ("+", "destroy()", "void")]),
 "factory": ("UserFactoryImpl", [("-", "pool", "ObjectPool")], [("+", "create()", "User"), ("-", "warm()", "void")]),
 "absfactory": ("AbstractUserFactoryProvider", [("-", "registry", "Map")], [("+", "resolve()", "UserFactory")]),
 "repo": ("«interface» UserRepository", [], [("+", "findById()", "User"), ("+", "save()", "void")]),
 "repoimpl": ("PostgresUserRepository", [("-", "pool", "ConnPool"), ("-", "shards", "int")], [("+", "findById()", "User"), ("+", "save()", "void")]),
 "cache": ("RedisUserCache", [("-", "ttl", "Duration"), ("-", "cluster", "RedisCluster")], [("+", "get()", "User"), ("+", "evict()", "void")]),
 "svc": ("UserService", [("-", "repo", "UserRepository"), ("-", "cache", "Cache")], [("+", "register()", "User"), ("+", "login()", "Session")]),
 "svcproxy": ("UserServiceProxy", [("-", "target", "UserService"), ("-", "tracer", "Tracer")], [("+", "register()", "User")]),
 "ctrl": ("UserController", [("-", "svc", "UserService"), ("-", "limiter", "RateLimiter")], [("+", "POST /users", "Response"), ("+", "GET /users/{id}", "Response")]),
 "gateway": ("ApiGateway", [("-", "routes", "RouteTable"), ("-", "waf", "Firewall")], [("+", "route()", "Response"), ("-", "authenticate()", "bool")]),
 "lb": ("LoadBalancer", [("-", "algorithm", "Strategy"), ("-", "targets", "List")], [("+", "pick()", "Node")]),
 "autoscaler": ("AutoScaler", [("-", "minReplicas", "int"), ("-", "maxReplicas", "int")], [("+", "scale()", "void"), ("-", "predict()", "int")]),
 "bus": ("EventBus", [("-", "brokers", "KafkaCluster"), ("-", "topics", "Set")], [("+", "publish()", "void"), ("+", "subscribe()", "void")]),
 "event": ("«abstract» DomainEvent", [("#", "id", "UUID"), ("#", "ts", "Instant")], [("+", "serialize()", "bytes")]),
 "created": ("UserCreatedEvent", [("-", "userId", "UUID")], [("+", "serialize()", "bytes")]),
 "saga": ("RegistrationSaga", [("-", "steps", "List"), ("-", "state", "SagaState")], [("+", "execute()", "void"), ("+", "compensate()", "void")]),
 "auth": ("AuthProvider", [("-", "issuer", "String"), ("-", "jwks", "KeySet")], [("+", "verify()", "Claims"), ("+", "rotateKeys()", "void")]),
 "session": ("SessionManager", [("-", "store", "SessionStore"), ("-", "idle", "Duration")], [("+", "open()", "Session"), ("+", "reap()", "void")]),
 "audit": ("AuditLogger", [("-", "sink", "LogSink"), ("-", "level", "Level")], [("+", "record()", "void")]),
 "metrics": ("MetricsCollector", [("-", "registry", "Prometheus")], [("+", "counter()", "void"), ("+", "histogram()", "void")]),
 "tracer": ("DistributedTracer", [("-", "sampler", "Sampler"), ("-", "exporter", "Jaeger")], [("+", "span()", "Span")]),
 "cfg": ("ConfigurationService", [("-", "source", "Consul"), ("-", "refresh", "Duration")], [("+", "get()", "String"), ("+", "watch()", "void")]),
 "flags": ("FeatureFlagService", [("-", "flags", "Map"), ("-", "rollout", "Percent")], [("+", "isEnabled()", "bool")]),
 "mail": ("NotificationDispatcher", [("-", "channels", "List"), ("-", "queue", "Queue")], [("+", "send()", "void"), ("-", "retry()", "void")]),
 "worker": ("BackgroundWorkerPool", [("-", "threads", "int"), ("-", "dlq", "DeadLetterQueue")], [("+", "submit()", "Future")]),
 "scheduler": ("CronScheduler", [("-", "jobs", "List")], [("+", "tick()", "void")]),
 "circuit": ("CircuitBreaker", [("-", "threshold", "int"), ("-", "state", "State")], [("+", "call()", "T")]),
 "mesh": ("ServiceMeshSidecar", [("-", "mtls", "bool"), ("-", "proxy", "Envoy")], [("+", "intercept()", "void")]),
 "kube": ("KubernetesOperator", [("-", "crd", "UserCRD"), ("-", "namespace", "String")], [("+", "reconcile()", "void")]),
 "hardcode": ("UserHashMap", [("-", "alice", "User"), ("-", "bob", "User")], [("+", "get()", "User")]),
}
E = [  # (a, b, kind_at_b, dash, label)  kinds: inherit arrow compose aggr
 ("user", "abs_user", "inherit", 0, None), ("factory", "ifactory", "inherit", 1, None), ("absfactory", "ifactory", "arrow", 1, "provides"),
 ("repoimpl", "repo", "inherit", 1, None), ("created", "event", "inherit", 0, None), ("svcproxy", "svc", "arrow", 1, "wraps"),
 ("svc", "repo", "arrow", 0, None), ("svc", "cache", "arrow", 0, None), ("ctrl", "svc", "arrow", 0, None), ("gateway", "ctrl", "arrow", 0, "routes"),
 ("lb", "gateway", "arrow", 0, None), ("autoscaler", "lb", "arrow", 1, "scales"), ("svc", "bus", "arrow", 1, "emits"), ("bus", "event", "aggr", 0, None),
 ("saga", "bus", "arrow", 0, None), ("saga", "svc", "arrow", 0, None), ("gateway", "auth", "arrow", 0, None), ("auth", "session", "arrow", 0, None),
 ("svc", "audit", "arrow", 1, None), ("svc", "metrics", "arrow", 1, None), ("svc", "tracer", "arrow", 1, None), ("svcproxy", "tracer", "arrow", 1, None),
 ("svc", "cfg", "arrow", 1, None), ("svc", "flags", "arrow", 1, None), ("bus", "mail", "arrow", 0, "notifies"), ("mail", "worker", "arrow", 0, None),
 ("scheduler", "worker", "compose", 0, None), ("svc", "circuit", "compose", 0, None), ("gateway", "mesh", "compose", 0, None),
 ("kube", "autoscaler", "arrow", 0, "manages"), ("kube", "svc", "arrow", 1, None), ("factory", "user", "arrow", 1, "creates"),
 ("repoimpl", "user", "arrow", 1, None), ("session", "user", "aggr", 0, None), ("hardcode", "user", "aggr", 0, "actually used"),
]
def th(n): return 36 + 30 * n
sizes = {k: len(v[1]) + len(v[2]) for k, v in C.items()}
adj = {}
for a, b, *_ in E: adj.setdefault(a, []).append(b); adj.setdefault(b, []).append(a)
pos, placed = {}, []
def ok(x, y, i):
    if x < 20 or y < 20 or x + TW > WORLD_W - 20 or y + th(sizes[i]) > WORLD_H - 20: return False
    return all(abs(x - px) > TW + 70 or abs(y - py) > max(th(sizes[i]), th(sizes[j])) + 60 for j, (px, py) in pos.items())
order_place = ["svc"]; seen = {"svc"}; q = ["svc"]
while q:
    c = q.pop(0)
    for n in adj.get(c, []):
        if n not in seen: seen.add(n); order_place.append(n); q.append(n)
for i in C:
    if i not in seen: order_place.append(i)
pos["svc"] = (WORLD_W / 2 - TW / 2, WORLD_H / 2 - 150)
near = {i: next((j for j in adj.get(i, []) if j in pos or j == "svc"), "svc") for i in C}
for i in order_place[1:]:
    anchor = next((j for j in adj.get(i, []) if j in pos), "svc"); px, py = pos[anchor]; best = None
    for rad in range(330, 1600, 40):
        for _ in range(60):
            a = R.uniform(0, 2 * math.pi); x, y = px + rad * math.cos(a) * 0.95, py + rad * math.sin(a) * 1.15
            if ok(x, y, i): best = (round(x), round(y)); break
        if best: break
    pos[i] = best or (R.randint(20, WORLD_W - TW - 20), R.randint(20, WORLD_H - 300))
ents = [{"id": i, "title": C[i][0], "x": pos[i][0], "y": pos[i][1], "split": len(C[i][1]),
         "fields": [[n, t, v] for v, n, t in C[i][1] + C[i][2]]} for i in C]
edges = []
for a, b, k, dash, lab in E:
    ed = {"a": a, "b": b, "ca": "none", "cb": k}
    if dash: ed["dash"] = True
    if lab: ed["label"] = lab
    edges.append(ed)
# order: users class first, then a shuffle, some fills deferred, edges as soon as both ends exist
ids = ["user"] + R.sample([i for i in C if i != "user"], len(C) - 1)
seq, pend, dropped, done = [], [], set(), set()
for i in ids:
    seq.append(["drop", i]); dropped.add(i)
    (seq.append(["fill", i]) if R.random() < 0.55 else pend.append(i))
    for k, e in enumerate(edges):
        if k not in done and e["a"] in dropped and e["b"] in dropped: done.add(k); seq.append(["edge", k])
    if pend and R.random() < 0.4: seq.append(["fill", pend.pop(R.randrange(len(pend)))])
seq += [["fill", i] for i in pend]
spec = {"seed": 8, "camera": "auto", "layout": "split", "style": "uml", "file": "architecture.drawio", "palette": "UML",
        "caption": "POV: designing the architecture\nfor app with 2 users", "entities": ents, "edges": edges, "order": seq}
json.dump(spec, open(sys.argv[1], "w"), indent=0); print(len(ents), "classes", len(edges), "relations", len(seq), "steps")
