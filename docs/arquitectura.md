# ReplyIQ — Arquitectura del Sistema

### Grafo Multi-Agente de Resolución de Tickets

| | |
|---|---|
| **Contexto de negocio** | Ver [`definicion-del-problema.md`](definicion-del-problema.md) |
| **Base empírica** | `ReplyIQ_EDA.ipynb` — corpus de 688.061 hilos (`twcs_processed.parquet`) |
| **Idioma de operación** | El sistema (prompts, corpus, respuestas) opera en inglés; la documentación está en español |

> Este documento es principalmente diagramático. Cada cifra proviene del EDA o de la definición del problema. Los elementos con **borde discontinuo** dependen de campos aún no calculados (`category`, `satisfaction_score`, señal terciaria de escalado) y se tratan como entradas pendientes del diseño, no como supuestos ya resueltos.

---

## 1. Flujo principal (online)

```mermaid
flowchart TD
    classDef pendiente stroke-dasharray: 6 4
    classDef humano fill:#f6e8c3,stroke:#b8860b,color:#333

    IN["Ticket entrante<br/>(tweet o hilo reconstruido, en inglés)"] --> ORQ

    subgraph GRAFO["Grafo de agentes (LangGraph — estado tipado y transiciones condicionales)"]
        ORQ["Orquestador (ReAct)<br/>identifica marca · decide qué herramientas invocar"]
        FIN["Control de costos (FinOps)<br/>enruta al modelo según prioridad"]
        DIAG["Diagnosticador (CoT)<br/>problema real · prioridad · riesgo de churn · ¿escalar?"]
        RAG["Recuperador RAG<br/>top-K hilos históricos de la misma marca"]
        RED["Redactor<br/>borrador ≤ 280 caracteres en el tono de la marca<br/>few-shot con hilos reales recuperados"]
        REF["Reflexión<br/>rúbrica: resuelve · tono · empatía · políticas · concisión"]
    end

    ORQ --> FIN --> DIAG
    DIAG -->|"marca con rag_viable = True<br/>(75 marcas · 97,8% del corpus)"| RAG
    DIAG -->|"marca en modo zero-shot<br/>(33 marcas · 2,2% del corpus)"| RED
    RAG --> RED
    RED --> REF
    REF -->|"falla algún criterio<br/>(máx. 2 regeneraciones)"| RED
    REF -->|"aprobado y sin escalado"| ENV["Envío supervisado"]
    REF -->|"escalado obligatorio<br/>o regeneraciones agotadas"| HITL["Revisión humana<br/>aprobar · editar · rechazar · escalar"]:::humano
    HITL -->|"aprueba / edita"| ENV
    HITL -->|"rechaza / escala"| CIERRE(["Gestión manual fuera del sistema"])

    CAT["category<br/>(pendiente — bootstrapping con LLM)"]:::pendiente -.->|"filtro adicional de metadatos"| RAG
    SAT["satisfaction_score<br/>(pendiente — inferencia de sentimiento en GPU)"]:::pendiente -.->|"post-filtro: descartar<br/>resoluciones con satisfacción baja"| RAG

    OBS["Observabilidad (LangSmith)<br/>por cada llamada: modelo · tokens · latencia · costo · trazas encadenadas"]
    GRAFO -.-> OBS
```

**Matriz de enrutamiento FinOps** (la distribución real de prioridad del corpus reemplaza al benchmark 30/45/20/5 del diseño preliminar):

| Prioridad | % real del corpus | Modelo asignado | Implicación |
|---|---|---|---|
| BAJO | 78,49% | Claude Haiku 4.5 | ~4 de cada 5 tickets van al modelo más económico |
| MEDIO | 17,66% | Claude Sonnet 5 | Carga intermedia dominante del resto |
| ALTO | 3,76% | Claude Sonnet 5 (contexto ampliado) | Minoritario |
| CRÍTICO | 0,09% | Claude Opus 5 | Marginal en volumen, máximo en calidad |

El costo por tier no se estima a priori: se mide con la telemetría de observabilidad contra la meta de diseño de **< USD 0,06 por ticket** (§3.2 de la definición del problema).

---

## 2. Condiciones de escalado a revisión humana

Criterios calibrados en el EDA (Sección 8). En conjunto activan revisión obligatoria para **45.520 hilos (6,62% del corpus)**.

```mermaid
flowchart TD
    classDef pendiente stroke-dasharray: 6 4
    classDef humano fill:#f6e8c3,stroke:#b8860b,color:#333

    T["Hilo diagnosticado"] --> C1{"¿priority = CRÍTICO?<br/>(score ≥ 6 · 0,09% de los hilos)"}
    C1 -->|sí| H
    C1 -->|no| C2{"¿total_turnos ≥ 6?<br/>(P95 del corpus válido)"}
    C2 -->|sí| H
    C2 -->|no| C3{"¿tasa_respuesta &lt; 0,30<br/>y total_turnos ≥ 3?<br/>(abandono en hilo largo)"}
    C3 -->|sí| H
    C3 -->|no| C4{"¿La Reflexión agotó sus<br/>2 regeneraciones sin aprobar?"}
    C4 -->|sí| H["Revisión humana obligatoria<br/>6,62% de los hilos"]:::humano
    C4 -->|no| A["Envío supervisado"]

    S3["Señal terciaria: similitud de embedding<br/>primer/último tweet &gt; 0,82<br/>(pendiente — requiere embeddings)"]:::pendiente -.-> H
```

**Dimensionamiento clave (hallazgo del EDA):** el 88,53% de los hilos con revisión obligatoria son de prioridad **MEDIO escalados solo por longitud del hilo** — no CRÍTICO/ALTO. El módulo de revisión humana se dimensiona para esa carga mayoritaria de casos largos sin señales de urgencia, y su interfaz debe dejar claro al agente que revisa un borrador generado por IA.

---

## 3. Pipeline de datos (offline)

```mermaid
flowchart LR
    classDef pendiente stroke-dasharray: 6 4

    TWCS[("TWCS crudo<br/>2.811.774 tweets")] --> EDA["EDA + reconstrucción de hilos<br/>+ priority / escalated / rag_viable"]
    EDA --> PQ[("twcs_processed.parquet<br/>688.061 hilos")]

    PQ --> IDX["Índice vectorial FAISS<br/>documentos de 75 marcas viables<br/>metadatos: brand · priority · turnos"]
    IDX --> PROD["Índice RAG en producción<br/>filtrado por marca obligatorio"]

    PQ -.-> CATB["Bootstrapping de category<br/>LLM grande sobre el primer tweet<br/>(pendiente)"]:::pendiente
    PQ -.-> SATB["satisfaction_score<br/>twitter-roberta sobre último tweet inbound<br/>(pendiente — requiere GPU)"]:::pendiente

    CATB -.->|"metadato category"| IDX
    SATB -.->|"habilita post-filtro y<br/>knowledge base de mejores prácticas"| IDX
    CATB -.-> DEST["Destilación<br/>clasificador ligero de categorías<br/>(DistilBERT sobre corpus pseudo-etiquetado)"]:::pendiente
    DEST -.->|"categorización rápida<br/>y de bajo costo"| PROD
```

Mientras `category` y `satisfaction_score` no existan, el RAG opera solo con filtro de marca y metadatos ya calculados; el post-filtro por satisfacción y la knowledge base de mejores prácticas quedan explícitamente condicionados a ese enriquecimiento posterior.

---

## 4. Responsabilidades por componente

| Componente | Responsabilidad (una línea) |
|---|---|
| **Orquestador** | Ciclo ReAct: razona sobre el ticket, identifica la marca e invoca herramientas (RAG, historial de cliente, prioridad) en el orden necesario |
| **Diagnosticador** | Chain-of-Thought explícito: problema real → categoría (cuando exista) → prioridad → riesgo de churn → decisión de escalado, en JSON auditable |
| **Control de costos (FinOps)** | Selecciona el modelo LLM por prioridad del ticket y registra el costo por llamada contra la meta de < USD 0,06/ticket |
| **Recuperador RAG** | Recupera top-K hilos históricos filtrando **siempre** por marca (75 marcas viables); extrae patrones de resolución; marcas restantes en zero-shot |
| **Redactor** | Genera el borrador (≤ 280 caracteres, tono de la marca) usando el diagnóstico y hilos reales como few-shot |
| **Reflexión** | Evalúa el borrador contra la rúbrica de 5 criterios; regenera con instrucción de corrección (máx. 2 veces) o escala |
| **Revisión humana** | Revisa hilo, diagnóstico, borrador y evidencia RAG en los casos del §2; puede aprobar, editar, rechazar o escalar |
| **Observabilidad** | Traza cada llamada (modelo, tokens, latencia, costo) y el encadenamiento entre agentes; alimenta el dashboard FinOps y la evaluación RAGAS |
| **Modelo destilado** | Clasificador ligero de categorías entrenado sobre pseudo-etiquetas del LLM grande, para categorización rápida y barata (fase posterior) |

---

## 5. Stack tecnológico

| Capa | Herramienta | Justificación en una frase |
|---|---|---|
| Orquestación de agentes | LangGraph | Grafo con estado tipado y transiciones condicionales, que es exactamente la topología de los §1–§2 |
| LLM económico (BAJO) | Claude Haiku 4.5 | El 78,49% del tráfico real es BAJO: el modelo más barato absorbe la gran mayoría del volumen |
| LLM intermedio (MEDIO/ALTO) | Claude Sonnet 5 | Equilibrio calidad/costo para el 21,4% de tickets con complejidad media-alta |
| LLM principal (CRÍTICO / anotador) | Claude Opus 5 | Máxima calidad para el 0,09% crítico y para el bootstrapping de `category` |
| Embeddings | all-MiniLM-L6-v2 (SBERT) | Local y sin costo por token para ~673.000 documentos; la mediana de 90 caracteres exige evaluar concatenar los primeros turnos del hilo |
| Base vectorial | FAISS | Índice local sin costo con filtrado por metadatos de marca, que es requisito estructural (Tensión 3) |
| Análisis de sentimiento | cardiffnlp/twitter-roberta-base-sentiment-latest | Entrenado específicamente en tweets (emojis y lenguaje informal), para calcular el `satisfaction_score` pendiente |
| Destilación | DistilBERT + HuggingFace Trainer | Entrenamiento local reproducible del clasificador de categorías sin costo de API |
| Observabilidad | LangSmith (extensión bonus) | Trazas completas por llamada integradas de forma nativa con LangGraph |
| Evaluación RAG | RAGAS (extensión bonus) | Métricas cuantitativas (faithfulness, relevancy, precision, recall) sobre muestra del corpus real |
| Interfaz de revisión humana | Streamlit | Panel funcional con mínimo código para un proyecto en solitario |
| API / empaquetado | FastAPI + Docker | Exposición del grafo como servicio y ejecución reproducible con un solo comando |

---

## Apéndice — Estructura de carpetas propuesta

Ajustada a un proyecto en solitario (sin entregables académicos):

```
reply-IQ/
├── README.md
├── requirements.txt
├── .env.example                 # variables de entorno (nunca el .env real)
├── docker-compose.yml
│
├── notebooks/
│   ├── ReplyIQ_EDA.ipynb        # EDA completo (hoy en la raíz; migrar aquí)
│   ├── 02_inferencia_categorias.ipynb   # bootstrapping de category (pendiente)
│   ├── 03_satisfaction_score.ipynb      # sentimiento en GPU (pendiente)
│   └── 04_destilacion.ipynb             # clasificador ligero (pendiente)
│
├── data/
│   └── twcs_processed.parquet   # corpus procesado (fuera de git si excede límites)
│
├── agents/
│   ├── orchestrator.py
│   ├── diagnosticador.py
│   ├── redactor.py
│   ├── reflexion.py
│   ├── finops.py
│   └── prompts/                 # prompts versionados por agente (en inglés)
│
├── rag/
│   ├── indexer.py               # construcción del índice FAISS
│   └── retriever.py             # búsqueda con filtrado por marca
│
├── data_pipeline/
│   ├── compute_features.py      # enriquecimiento: category, satisfaction, señal 3
│   └── label_categories.py      # bootstrapping con LLM grande
│
├── finops/
│   ├── router.py                # selección dinámica de modelo
│   └── dashboard.py             # dashboard Streamlit de costos
│
├── evaluation/
│   └── ragas_eval.py
│
├── interface/
│   └── human_in_loop.py         # panel Streamlit de revisión humana
│
└── docs/
    ├── definicion-del-problema.md
    └── arquitectura.md          # este documento
```
