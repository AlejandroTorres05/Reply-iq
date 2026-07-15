# ReplyIQ — Definición del Problema

### Sistema Multi-Agente de Resolución de Tickets sobre Conversaciones Reales de Soporte al Cliente

| | |
|---|---|
| **Tipo de proyecto** | Proyecto personal de portafolio |
| **Estado** | EDA completo · Corpus procesado y exportado · Diseño de sistema en curso |
| **Dataset base** | Customer Support on Twitter (TWCS) |
| **Corpus procesado** | 688.061 hilos de conversación (`twcs_processed.parquet`) |
| **Idioma del sistema** | Inglés (ver justificación en §3.3) |

> Este documento define el contexto de negocio, el reto técnico y los objetivos de ReplyIQ. Toda afirmación cuantitativa está respaldada por el Análisis Exploratorio de Datos (EDA) documentado en `ReplyIQ_EDA.ipynb`, o está explícitamente marcada como un supuesto de diseño no derivado de los datos. La arquitectura técnica, el stack tecnológico y el roadmap de implementación se documentan por separado (ver §9).

---

## 1. Contexto del Proyecto

ReplyIQ es un proyecto personal construido para portafolio: el diseño, la ingeniería de datos y la implementación son responsabilidad de un único desarrollador, sin restricciones de equipo ni de calendario externo. El objetivo es demostrar, sobre datos reales y con rigor de ingeniería, la construcción de un sistema de IA capaz de resolver tickets de soporte al cliente sin partir de un dataset etiquetado.

A diferencia de un ejercicio con datos sintéticos o pre-estructurados, este proyecto parte de tweets reales, sin categorías, sin prioridad y sin ninguna de las variables de negocio que un sistema de soporte necesita. Todo el trabajo de convertir ese texto crudo en una base de conocimiento utilizable — y de documentar honestamente qué tan bien funciona cada decisión de ingeniería — es el núcleo del proyecto.

---

## 2. Dataset Seleccionado y Justificación

### 2.1 Dataset

| **Campo** | **Detalle** |
| --- | --- |
| **Nombre** | Customer Support on Twitter (TWCS) |
| **Fuente** | Kaggle — [kaggle.com/datasets/thoughtvector/customer-support-on-twitter](http://kaggle.com/datasets/thoughtvector/customer-support-on-twitter) |
| **Volumen bruto** | 2.811.774 tweets (1.537.843 inbound / 1.273.931 outbound) |
| **Rango temporal nominal** | 2008-05-08 a 2017-12-03 — pero el 99,9% del corpus válido corresponde a 2017 (ver limitación en §3.3) |
| **Formato original** | CSV — una fila por tweet |
| **Campos clave** | `tweet_id`, `author_id`, `inbound`, `created_at`, `text`, `response_tweet_id`, `in_response_to_tweet_id` |
| **Marcas identificadas** | 108 `author_id` outbound únicos, tratados como 108 marcas independientes (Apple, Amazon, Uber, Delta, Spotify, Airbnb, PlayStation, Xbox, y operadores del Reino Unido como Virgin Trains, GWR, TfL y Sainsbury's, entre otras) |
| **Idioma** | Inglés (93,9% del corpus raíz; el resto se excluye — ver §3.3) |
| **Licencia y uso** | Dataset público en Kaggle. El autor del dataset permite uso no comercial/académico; el uso comercial requiere contacto directo con el creador. Este proyecto es de portafolio, sin fines comerciales. |

### 2.2 Justificación de Selección

* **Datos 100% reales:** cada tweet fue publicado por un cliente real hacia una empresa real, con la frustración, el lenguaje coloquial y la urgencia genuina que eso implica — algo imposible de replicar con datos sintéticos.
* **Escala suficiente:** 2,8 millones de tweets crudos permiten construir un corpus de cientos de miles de hilos de conversación, con volumen suficiente para un índice RAG robusto y para el entrenamiento de un modelo destilado.
* **Diversidad de marcas y dominios:** el dataset incluye soporte de telecomunicaciones, aerolíneas, streaming, e-commerce, videojuegos, banca y transporte público, lo que enriquece el espacio de problemas que el sistema debe resolver.
* **Conversaciones multi-turno reconstruibles:** los campos `response_tweet_id` e `in_response_to_tweet_id` permiten reconstruir hilos completos de conversación, equivalentes a un ticket con su historial — confirmado y cuantificado en el EDA (§3.3).
* **Variables de negocio calculables desde los datos:** tiempo de primera respuesta real, número de turnos por hilo (proxy de complejidad) y señales de escalado, todas derivadas empíricamente y no asumidas.
* **Diversidad de temas de IA aplicables:** el corpus permite trabajar RAG sobre conversaciones históricas reales, razonamiento estructurado para diagnóstico de intención, arquitecturas multi-agente para triaje y enrutamiento, control de costos sobre varianza real de complejidad, y destilación de modelos con texto genuino (ver §6).

### 2.3 Fundamento Empírico: Resultados del EDA

El EDA (`ReplyIQ_EDA.ipynb`) no fue un paso exploratorio rutinario: fue la fase que determinó el tamaño real del corpus, qué marcas son viables para el índice RAG, en qué idioma opera el sistema y cómo se calibran las señales de prioridad y escalado. Ninguna cifra de este documento antecede al EDA — todas fueron confirmadas o corregidas por él.

**Pipeline de transformación del corpus:**

| Etapa | Filtro aplicado | Hilos resultantes |
|---|---|---|
| Reconstrucción de hilos | Tweets raíz inbound sin `in_response_to_tweet_id` | 787.346 |
| Calidad de hilo | Tasa de respuesta de la empresa ≥ 30% | 740.457 |
| Idioma | Tweet raíz detectado como inglés | 690.640 |
| Consistencia temporal | Año del tweet raíz = 2017 | 690.242 |
| Consistencia de SLA | Primera respuesta ≤ 168 horas | **688.061 (corpus final)** |

**Cobertura de marcas para el índice RAG:**

| Métrica | Valor |
|---|---|
| Marcas identificadas | 108 |
| Marcas con ≥ 1.000 hilos válidos (viables para RAG) | 75 |
| Hilos cubiertos por esas 75 marcas | 673.074 (97,8% del corpus) |
| Marcas en modo zero-shot (sin masa crítica para RAG) | 33 (14.987 hilos, 2,2% del corpus) |
| Concentración | Las 2 marcas más grandes agrupan el 18,7% del corpus |

### 2.4 Ingeniería de Datos Requerida (Diferenciador Técnico)

TWCS no trae ninguna de las variables de negocio que el sistema necesita. La siguiente tabla documenta qué se calculó ya durante el EDA (con parámetros calibrados empíricamente) y qué queda pendiente para las siguientes fases del proyecto:

| **Variable** | **Descripción** | **Estado** |
| --- | --- | --- |
| `priority` | Score de 0–10 sobre urgencia léxica, recurrencia del cliente, longitud del hilo y menciones de acción externa (legal/regulador) | ✅ Calculada y calibrada en el EDA (umbrales validados sobre el corpus real) |
| `escalated` | Flag basado en longitud del hilo (≥ 6 turnos) y tasa de respuesta baja en hilos largos | ✅ Calculada — señal terciaria por similitud de embedding queda pendiente |
| `rag_viable` | Marca con volumen suficiente (≥ 1.000 hilos) para indexación confiable | ✅ Calculada |
| `category` | Clasificación del ticket (Login/Acceso, Pago/Facturación, Envío/Entrega, etc.) mediante LLM sobre el primer tweet del cliente | ⏳ Pendiente — bootstrapping con LLM grande |
| `satisfaction_score` | Proxy de satisfacción vía análisis de sentimiento del último tweet del cliente en el hilo | ⏳ Pendiente — requiere inferencia con `cardiffnlp/twitter-roberta-base-sentiment-latest` sobre GPU |

---

## 3. Contexto Empresarial e Impacto Económico

### 3.1 Contexto Hipotético: El Consorcio de Soporte Digital

Para darle coherencia empresarial al uso de datos de múltiples marcas reales, el proyecto adopta el siguiente marco hipotético:

> ClearDesk es una empresa de tecnología B2B especializada en outsourcing de soporte al cliente. Gestiona operaciones de atención para 108 marcas en sectores de telecomunicaciones, e-commerce, aerolíneas, entretenimiento digital, banca y transporte, principalmente en Norteamérica y el Reino Unido — mercados de habla inglesa, consistentes con el idioma del corpus operativo (§2.3). De esas 108 marcas, 75 tienen volumen histórico suficiente para alimentar el índice RAG del sistema; las 33 restantes se atienden en modo zero-shot. ClearDesk opera centros de atención con 1.400 agentes humanos y procesa más de 800.000 interacciones de soporte al mes a través de canales digitales, incluyendo Twitter/X como canal primario de contacto para la mayoría de sus cuentas.

La razón por la que ClearDesk opera con datos de múltiples marcas distintas es estructural al modelo de negocio de outsourcing: sus agentes atienden clientes de Apple, Amazon, Uber, Delta y otras marcas simultáneamente desde la misma plataforma. El sistema de IA debe contextualizar la respuesta según la marca del ticket en turno, no según una sola empresa — y debe hacerlo sin mezclar el contexto de una marca con el de otra (ver Tensión 3, §4.2).

**Este marco no es solo hipotético.** Empresas reales operan bajo este modelo exacto: **Teleperformance** opera en más de 100 países con más de 500.000 empleados, ofreciendo soporte en 300+ idiomas para cientos de marcas cliente; **Concentrix** ofrece servicios de experiencia de cliente y BPO vertical para múltiples industrias bajo infraestructura centralizada; **Conduent** gestiona funciones de atención al cliente (por ejemplo, facturación y beneficios en salud) para múltiples clientes corporativos. Las tres son compañías cotizadas y verificables, y todas gestionan el soporte de numerosas marcas de terceros simultáneamente — el modelo de negocio detrás de ClearDesk es una simplificación realista de una industria que existe hoy.

### 3.2 Línea Base Operativa y Objetivos con IA

Esta sección distingue explícitamente entre **datos medidos sobre el corpus real** (EDA) y **supuestos de diseño** del contexto hipotético ClearDesk que aún no tienen contraparte medible en el dataset. Mezclar ambos sin distinción sería engañoso.

**A. Línea base medida sobre el corpus (688.061 hilos, EDA §5, §7, §8):**

| **Métrica** | **Valor medido** |
| --- | --- |
| Tiempo de primera respuesta — promedio | 3,9 horas (mediana: 26 minutos — distribución con cola muy larga; la media está dominada por un subconjunto de hilos con respuesta tardía) |
| Hilos con más de 5 turnos (posible complejidad o no resolución) | 6,55% |
| Hilos que requieren revisión humana obligatoria (`escalated=True` o `priority=CRÍTICO`) | 6,62% |
| Hilos de un solo intercambio cliente↔empresa* | 63,44% |
| Distribución de prioridad inferida (BAJO / MEDIO / ALTO / CRÍTICO) | 78,49% / 17,66% / 3,76% / 0,09% |

\* Proxy débil de resolución en primer contacto: un hilo corto puede significar resolución exitosa o abandono silencioso del cliente. El EDA documenta esta ambigüedad como limitación (no hay campo de satisfacción confirmado en el corpus todavía — ver §2.4). No se reporta como "tasa de resolución" para evitar una afirmación que el dato no respalda.

**B. Objetivos de diseño con IA (supuestos del contexto ClearDesk, no derivados del dataset):**

| **Objetivo** | **Meta propuesta** |
| --- | --- |
| Tiempo de primera respuesta | < 8 minutos |
| Hilos con más de 5 turnos | Reducir de 6,55% (línea base real) a < 4% |
| Consistencia de respuesta entre agentes para el mismo tipo de ticket | Estandarizada por marca y categoría |
| Costo por interacción resuelta por IA | < USD 0,06 por ticket |
| Capacidad de procesar picos de demanda | Elástica (10x de capacidad en < 2 minutos) |

La distribución real de prioridad diverge fuertemente de un benchmark típico de industria (que asumiría ~5% CRÍTICO / 20% ALTO / 45% MEDIO / 30% BAJO): Twitter como canal produce hilos dominantemente cortos y clientes mayoritariamente de contacto único (85,26% de los autores contacta una sola vez). Esto no es un error de calibración — es una característica estructural del canal, y tiene una implicación directa de diseño: el módulo de supervisión humana debe dimensionarse para una carga mayoritaria de prioridad MEDIA por longitud de hilo, no de CRÍTICO/ALTO como podría asumirse a priori.

---

## 4. Planteamiento del Problema

### 4.1 La Pregunta Central

> ¿Es posible construir un sistema de IA que aprenda a resolver tickets de soporte al cliente directamente desde conversaciones reales — sin etiquetas previas, sin categorías predefinidas y operando sobre múltiples marcas simultáneamente — con calidad medible, costo controlado y capacidad de escalar de forma elástica ante picos de demanda?

### 4.2 Por Qué Este Problema Es Difícil

**Tensión 1 — Aprendizaje sin supervisión inicial.** El dataset no tiene etiquetas de categoría, prioridad ni resolución. El sistema no puede usar un clasificador supervisado tradicional desde el día uno. Debe inferir estas variables a partir del texto en lenguaje natural, validarlas y usarlas para construir sus propios datos de entrenamiento: LLM grande como anotador → datos pseudo-etiquetados → modelo destilado. La calidad del sistema depende directamente de qué tan bien se diseñe ese ciclo.

**Tensión 2 — Lenguaje real vs. lenguaje de soporte.** Los clientes en Twitter no escriben tickets formales. El EDA confirmó que el 96,3% de los tweets del corpus contiene menciones (`@marca`), 14,3% contiene URLs y 10,6% contiene emojis — ruido estructural que degrada el embedding semántico si no se limpia. La mediana de longitud del texto ya limpio es de apenas 90 caracteres: corta para embeddings de alta calidad. Un sistema entrenado sobre texto limpio y estructurado falla sistemáticamente ante este tipo de input real, corto y ruidoso. Esa robustez debe medirse, no asumirse.

**Tensión 3 — Multi-marca sin confusión de contexto.** Un mismo tipo de problema (p. ej. "no puedo acceder a mi cuenta") tiene resoluciones radicalmente distintas según la marca. El sistema debe identificar la marca del ticket y usar únicamente las resoluciones históricas de esa marca como referencia en el RAG. El corpus real confirma que esto no es trivial: 75 de 108 marcas concentran volumen suficiente para un índice confiable, pero las dos marcas más grandes ya agrupan el 18,7% del corpus — el filtrado por metadatos de marca en el índice vectorial no es opcional, es estructural.

**Tensión 4 — Costo vs. calidad en tiempo real.** Responder en minutos con calidad alta y costo bajo son objetivos que se oponen cuando la complejidad del ticket varía enormemente. Un tweet de "olvidé mi contraseña" no debería consumir los mismos recursos que una queja con historial de contactos repetidos. El sistema de control de costos debe tomar decisiones de enrutamiento de modelos en tiempo real, documentadas y auditables.

**Tensión 5 — Supervisión humana sin convertirse en cuello de botella.** La revisión humana es un requisito ético y de calidad, pero si cada ticket la requiere, el sistema pierde su ventaja de escala. El EDA muestra que solo el 6,62% de los hilos cumple los criterios actuales de escalado obligatorio — el reto es mantener esa selectividad mientras se demuestra que los criterios de escalado funcionan correctamente sobre casos reales del dataset.

### 4.3 Alcance del Sistema

ReplyIQ debe:

* Procesar un tweet entrante de un cliente (o un hilo reconstruido) e identificar la marca, la intención y el nivel de urgencia.
* Recuperar conversaciones históricas similares de la misma marca para fundamentar la respuesta.
* Generar un borrador de respuesta en el estilo y tono de la marca correspondiente.
* Validar el borrador con un ciclo de revisión automática antes de presentarlo para aprobación.
* Enrutar el ticket al modelo LLM más adecuado según la complejidad estimada.
* Escalar a revisión humana cuando los criterios de riesgo se cumplan.
* Registrar cada llamada a un modelo con su latencia, costo y métricas de calidad.
* Proveer un modelo destilado ligero para categorización de alta velocidad y bajo costo.

### 4.4 Lo Que el Sistema NO Debe Hacer

* No debe enviar respuestas directamente al cliente sin revisión humana en tickets de alto riesgo.
* No debe confundir el contexto de una marca con el de otra al generar respuestas.
* No debe heredar los sesgos del modelo grande usado como anotador sin documentarlos.
* No debe operar sin trazabilidad: cada decisión del sistema debe ser auditable.

---

## 5. Temas de Desarrollo de IA que se Quieren Trabajar con Este Proyecto

| **Tema** | **Cómo se aplica en ReplyIQ** |
| --- | --- |
| **Prompt Engineering** | Prompts por agente con ejemplos reales filtrados por marca |
| **Chain-of-Thought** | Razonamiento explícito del diagnóstico: intención → categoría → prioridad → ruta |
| **ReAct** | Orquestador: razonar → invocar herramienta de recuperación → observar resultado → continuar |
| **Reflexión / autocrítica** | Evaluación del borrador contra una rúbrica, con regeneración si falla |
| **Sistemas multi-agente** | Grafo de agentes especializados coordinados por un orquestador central |
| **Human-in-the-Loop** | Revisión obligatoria para tickets de alto riesgo, con criterios auditables y calibrados sobre datos reales (§3.2) |
| **Transfer Learning / Destilación** | Fine-tuning de un modelo pequeño sobre hilos pseudo-etiquetados por un modelo grande |
| **FinOps aplicado a IA** | Enrutamiento dinámico de modelos, seguimiento de costos y proyección de gasto |
| **RAG** | Índice vectorial sobre hilos históricos reales, filtrado por marca |
| **Observabilidad** | Trazas completas de llamadas a modelos y métricas de calidad de la generación |

---

## 6. Extensiones Propuestas (Bonus)

Como extensión sobre el alcance base del proyecto, se plantea incorporar:

* **LangGraph** como framework de orquestación del grafo de agentes, con estado explícito y transiciones condicionales — en lugar de una cadena lineal simple.
* **LangSmith** para trazabilidad completa de cada llamada a un modelo: latencia, tokens, costo y encadenamiento entre agentes.
* **RAGAS** para evaluar cuantitativamente la calidad del pipeline RAG (faithfulness, answer relevancy, context precision y context recall) sobre un conjunto de evaluación muestreado del corpus real.

Estas herramientas no son necesarias para que el sistema funcione, pero elevan la calidad de observabilidad y evaluación del proyecto a un estándar más cercano al de producción.

---

## 7. Consideraciones Éticas y de Privacidad

El uso de datos reales de Twitter introduce responsabilidades éticas concretas:

* **Anonimización:** los `author_id` originales ya están anonimizados en el dataset TWCS. Esa anonimización se mantiene en todos los ejemplos de la documentación y de la demo.
* **Sesgos detectables y documentables:** el dataset real permite identificar sesgos genuinos — ¿responde una marca más rápido que otra? El EDA ya documenta una varianza extrema entre marcas (de 2,4 minutos a más de 24 horas de mediana). Estos hallazgos se documentan, no se ignoran.
* **Sesgo heredado del modelo anotador:** el modelo destilado aprende de un LLM grande que tiene sus propios sesgos. Se debe comparar la categoría asignada por el modelo grande vs. la del modelo destilado y documentar discrepancias sistemáticas.
* **Transparencia del sistema:** el agente humano siempre debe saber que está revisando un borrador generado por IA, no una respuesta de otro agente humano.
* **Riesgos en producción:** se debe mantener una sección de riesgos y mitigaciones que considere respuestas incorrectas que dañen la reputación de una marca, alucinaciones sobre políticas de empresa inexistentes, y fallas del sistema en momentos de pico de demanda.
* **Vigencia del corpus:** el 99,9% del corpus válido corresponde a 2017. El índice RAG no refleja las políticas de soporte actuales de ninguna marca — es una base de conocimiento histórica para fines de portafolio y prueba de concepto, no una fuente de verdad operativa vigente.

---

## 8. Limitaciones Conocidas del Corpus

Documentadas empíricamente durante el EDA (`ReplyIQ_EDA.ipynb`, Sección 9.2) y con impacto directo en el diseño del sistema:

* El corpus es un snapshot estático de 2017 — no permite análisis de tendencias temporales ni drift conceptual.
* La mediana de 90 caracteres de texto limpio es corta para embeddings semánticos de alta calidad.
* `satisfaction_score` y la señal de escalado por similitud de embedding están pendientes de cálculo (requieren GPU) y no están en `twcs_processed.parquet` todavía.
* 33 de 108 marcas no tienen masa crítica para el índice RAG y operarán en modo zero-shot, con calidad de respuesta esperada inferior.
* El silencio del cliente tras la última respuesta de la empresa es ambiguo: puede indicar resolución exitosa o abandono frustrado, y el corpus no permite distinguir ambos casos.

---

## 9. Alcance de Este Documento y Próximos Documentos

Este documento cubre exclusivamente el contexto de negocio, el planteamiento del problema y los objetivos del proyecto. Deliberadamente **no** incluye la arquitectura técnica, el stack tecnológico ni el roadmap de implementación — esos se documentarán en archivos separados dentro de `docs/` una vez validados contra los hallazgos de este EDA, para mantener cada documento enfocado en una sola responsabilidad.
