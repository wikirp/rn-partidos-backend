# Para correr el servidor
import uvicorn 
import traceback

# Para el manejo de los datos
import pandas as pd

# Para gestionar el servidor
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
import asyncio

# Para el modelo de las llamadas a la api 
from pydantic import BaseModel

# Para estandarizar los datos
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, classification_report

# Manejo de la red neurona
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.layers import Input
from tensorflow.keras.optimizers import Adam

# Carga los datos para el entrenamiento
df = pd.read_csv("partidos_con_basura.csv")

# Inicia el servidor
app = FastAPI()

# Gestiona el middleware, esta raro pero es necesario para que el server funcione 
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Nombres de las columnas
NOMBRES_VARIABLES = [
    "localia_mx",
    "posicion_tabla_mx",
    "racha_victorias",
    "goles_favor",
    "goles_contra",
    "posesion",
    "tiros_totales",
    "tiros_a_puerta",
    "corners",
    "faltas_cometidas",
    "tarjetas_amarillas",
    "tarjetas_rojas",
    "clima_grados",
    "asistencia_estadio",
    "cervezas_vendidas"
]

# Modelo de datos que esperamos recibir 
class Payload(BaseModel):
    features_activas: list[int]

# Habilita el endpoint para las llamadas
@app.post("/prediccion_partido")
async def entrenar_predecir(payload: Payload):
    
    # Funcion que entrena el modelo
    async def entrenador():
        
        # Captura errores
        try:
            
            # Recupera las variables que se seleccionaron
            activas = payload.features_activas
            
            # Verifica que si haya variables seleccionadas
            if sum(activas) == 0:
                yield "No hay datos para entrenar"
                return
            
            #Envia poco a poco los datos 
            yield "Construyendo arreglo de entrenamiento"
            
            # Construye el arreglo de entrenamiento
            variables_seleccionadas = [
                NOMBRES_VARIABLES[i] for i in range(len(activas)) if activas[i] == 1
            ]

            # Envia actualizacion del proceso
            yield "Contruyendo red"
            
            # Arma los arreglos para el entrenamiento
            x = df[variables_seleccionadas]
            y = df['resultado']
            
            # Estandariza los datos para entrenar
            scaler = StandardScaler()
            x_scaled = scaler.fit_transform(x)

            # Construye el modelo 
            model = Sequential()
            
            # Agrega las capas
            model.add(Input((len(variables_seleccionadas),)))
            model.add(Dense(2*len(variables_seleccionadas), activation="relu"))
            model.add(Dense(1, activation="sigmoid"))
            
            # Compila el modelo
            model.compile(
                loss="binary_crossentropy",
                optimizer=Adam(learning_rate=0.001),
                metrics=["accuracy"]
            )
            
            # Entrena el modelo
            model.fit(
                x_scaled, y,
                epochs=150,
                batch_size=16,
                verbose=1
            )
            
            # Escenario de prueba
            escenario_actual = {
                'localia_mx': [1], 
                'posicion_tabla_mx': [1],  # Superlíderes
                'racha_victorias': [5],    # Racha máxima
                'goles_favor': [25],       # Máxima goleada
                'goles_contra': [2], 
                'posesion': [68.0],        # Dominio absoluto
                'tiros_totales': [22],     # Bombardeo constante
                'tiros_a_puerta': [12],    
                'corners': [10],
                'faltas_cometidas': [5],
                'tarjetas_amarillas': [0], 
                'tarjetas_rojas': [0],     
                'clima_grados': [22.0], 
                'asistencia_estadio': [80000],
                'cervezas_vendidas': [45000]
            }
            
            # Construye un DataFrame con el escenario de prueba 
            df_actual = pd.DataFrame(escenario_actual)[variables_seleccionadas]
            
            # Estandariza los datos de prueba 
            df_actual_scaled = scaler.transform(df_actual)
            
            # Haz la prediccion
            prediccion_proba = model.predict(df_actual_scaled)[0][0]
            
            # Ajusta la prediccion
            confianza_porcentaje = round(prediccion_proba * 100, 2)

            if prediccion_proba >= 0.5:
                resultado_texto = "🇲🇽 Gana México"
                confianza_final = confianza_porcentaje
            else:
                resultado_texto = "🇺🇸 Gana USA"
                confianza_final = 100 - confianza_porcentaje
                
            # Envia el resultado
            yield f"FINAL|{resultado_texto}|{confianza_final}%"
            
        # Captura los errores
        except Exception as e:
            print('error', e)
            traceback.print_exc
            
    # Respondes a la llamada a la api, ejecutando la funcion entrenador()
    return StreamingResponse(entrenador(), media_type='text/plain')

# Ejecuta el servidor
if __name__ == "__main__":
    print("Iniciando servidor Uvicorn...")
    uvicorn.run(app, host="127.0.0.1", port=8000)
