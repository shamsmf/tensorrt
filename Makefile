# Read ENVIRONMENT from .env.llm — drives compose file selection automatically.
#   ENVIRONMENT=DEV  → docker-compose.yml + docker-compose-dev.yml
#   ENVIRONMENT=PROD → docker-compose.yml + docker-compose-prod.yml
ENVIRONMENT := $(shell grep -E '^ENVIRONMENT=' .env.llm | cut -d= -f2 | tr -d '[:space:]')

APP_ENV = --env-file .env --env-file .env.llm
APP_FILES = -f docker-compose.yml

ifeq ($(ENVIRONMENT),PROD)
  ALL_FILES = -f docker-compose.yml -f docker-compose-prod.yml
  LLM_ENV   = --env-file .env.llm
  LLM_FILES = -f docker-compose-prod.yml
  LLM_STOP  = down
  LLM_STOP_V = down -v
else
  ALL_FILES = -f docker-compose.yml -f docker-compose-dev.yml
  LLM_ENV   = $(APP_ENV)
  LLM_FILES = -f docker-compose.yml -f docker-compose-dev.yml
  LLM_STOP  = stop llm
  LLM_STOP_V = rm -fsv llm
endif

.PHONY: \
  build up up-d up-build up-d-build down down-v \
  llm-build llm-up llm-up-d llm-up-build llm-up-d-build llm-down llm-down-v \
  app-build app-up app-up-d app-up-build app-up-d-build app-down app-down-v \
  help

help:
	@echo ""
	@echo "  ENVIRONMENT=$(ENVIRONMENT)  (from .env.llm — change it there to switch dev/prod)"
	@echo ""
	@echo "  Full stack (app + LLM)"
	@echo "    make build         docker compose build"
	@echo "    make up            docker compose up            (foreground)"
	@echo "    make up-d          docker compose up -d         (detached)"
	@echo "    make up-build      docker compose up --build    (foreground + build)"
	@echo "    make up-d-build    docker compose up -d --build (detached + build)"
	@echo "    make down          docker compose down"
	@echo "    make down-v        docker compose down -v"
	@echo ""
	@echo "  LLM container only  (run on LLM server)"
	@echo "    make llm-build / llm-up / llm-up-d / llm-up-build / llm-up-d-build / llm-down / llm-down-v"
	@echo ""
	@echo "  App services only   (db, web, redis, celery — run on app server)"
	@echo "    make app-build / app-up / app-up-d / app-up-build / app-up-d-build / app-down / app-down-v"
	@echo ""

# ── Full stack ─────────────────────────────────────────────────────────────────
build:
	docker compose $(APP_ENV) $(ALL_FILES) build

up:
	docker compose $(APP_ENV) $(ALL_FILES) up

up-d:
	docker compose $(APP_ENV) $(ALL_FILES) up -d

up-build:
	docker compose $(APP_ENV) $(ALL_FILES) up --build

up-d-build:
	docker compose $(APP_ENV) $(ALL_FILES) up -d --build

down:
	docker compose $(APP_ENV) $(ALL_FILES) down

down-v:
	docker compose $(APP_ENV) $(ALL_FILES) down -v

# ── LLM server only ────────────────────────────────────────────────────────────
llm-build:
	docker compose $(LLM_ENV) $(LLM_FILES) build llm

llm-up:
	docker compose $(LLM_ENV) $(LLM_FILES) up llm

llm-up-d:
	docker compose $(LLM_ENV) $(LLM_FILES) up -d llm

llm-up-build:
	docker compose $(LLM_ENV) $(LLM_FILES) up --build llm

llm-up-d-build:
	docker compose $(LLM_ENV) $(LLM_FILES) up -d --build llm

llm-down:
	docker compose $(LLM_ENV) $(LLM_FILES) $(LLM_STOP)

llm-down-v:
	docker compose $(LLM_ENV) $(LLM_FILES) $(LLM_STOP_V)

# ── App services only ──────────────────────────────────────────────────────────
app-build:
	docker compose $(APP_ENV) $(APP_FILES) build

app-up:
	docker compose $(APP_ENV) $(APP_FILES) up

app-up-d:
	docker compose $(APP_ENV) $(APP_FILES) up -d

app-up-build:
	docker compose $(APP_ENV) $(APP_FILES) up --build

app-up-d-build:
	docker compose $(APP_ENV) $(APP_FILES) up -d --build

app-down:
	docker compose $(APP_ENV) $(APP_FILES) down

app-down-v:
	docker compose $(APP_ENV) $(APP_FILES) down -v
