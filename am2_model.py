#!/usr/bin/env python3
"""
Modèle AM2 (Anaerobic Digestion Model 2) selon Donoso-Bravo et al. 2015
Simule la digestion anaérobie et calcule la production de CH₄ et biogaz
"""

import numpy as np
import pandas as pd
from scipy.integrate import odeint
from typing import Dict, Tuple, List
import warnings
warnings.filterwarnings('ignore')


class AM2Model:
    """
    Modèle AM2 pour la simulation de digestion anaérobie
    Variables d'état: S0, S1, S2, X1, X2, IC
    """
    
    def __init__(self, reactor_volume: float = 7650000.0):
        """
        Initialise le modèle AM2
        
        Parameters:
        -----------
        reactor_volume : float
            Volume du réacteur en litres
        """
        self.V = reactor_volume  # Volume réacteur [L]
        
        # Paramètres par défaut (seront mis à jour par LSTM)
        self.default_params = {
            # Hydrolyse
            'k_H': 2.523897463816837,        # Constante de vitesse d'hydrolyse [1/d]
            'K_X': 1.7475467908038695,         # Constante de demi-saturation pour hydrolyse [g COD/L]
            
            # Acidogénèse
            'mu_m1': 5.0,      # Taux de croissance max acidogènes [1/d]
            'K_S1': 0.7559680346331185,        # Constante de demi-saturation S1 [g COD/L]
            'Y_X1': 0.14448699302817838,       # Rendement acidogènes [g COD/g COD]
            
            # Méthanogénèse
            'mu_m2': 3.0,     # Taux de croissance max méthanogènes [1/d]
            'K_S2': 0.1,        # Constante de demi-saturation S2 [g COD/L]
            'K_I': 12.64490478354099,        # Constante d'inhibition [g COD/L]
            'Y_X2': 0.8,       # Rendement méthanogènes [g COD/g COD]
            
            # Carbone inorganique
            'f_IC_S1': 0.0001,   # Fraction IC de S1 [mol C/g COD]
            'f_IC_S2': 0.001,   # Fraction IC de S2 [mol C/g COD]
            
            # Hydraulique
            'HRT': 10.0,         # Temps de rétention hydraulique [d]
            'D': 1/10.0          # Taux de dilution [1/d]
        }
        
        # États initiaux par défaut
        self.default_initial_state = {
            'S0': 50.0,   # Substrat complexe [g COD/L]
            'S1': 5.0,    # Substrat soluble [g COD/L]
            'S2': 2.0,    # Acides volatils [g COD/L]
            'X1': 1.0,    # Biomasse acidogène [g COD/L]
            'X2': 1.0,    # Biomasse méthanogène [g COD/L]
            'IC': 0.1     # Carbone inorganique [mol C/L]
        }
        
        # Conversion factors
        self.CH4_conversion = 0.00035  # g COD/L/h → Nm³/h
        self.IC_to_CO2 = 22.4 / 1000   # mol/L → Nm³/L à STP
    
    def am2_equations(self, state: List[float], t: float, 
                     params: Dict, inputs: Dict) -> List[float]:
        """
        Système d'équations différentielles du modèle AM2
        
        Parameters:
        -----------
        state : List[float]
            État actuel [S0, S1, S2, X1, X2, IC]
        t : float
            Temps
        params : Dict
            Paramètres du modèle
        inputs : Dict
            Entrées (charge organique, etc.)
            
        Returns:
        --------
        List[float]
            Dérivées [dS0/dt, dS1/dt, dS2/dt, dX1/dt, dX2/dt, dIC/dt]
        """
        S0, S1, S2, X1, X2, IC = state
        
        # Éviter valeurs négatives
        S0, S1, S2, X1, X2, IC = map(lambda x: max(x, 1e-6), [S0, S1, S2, X1, X2, IC])
        
        # Paramètres
        k_H = params['k_H']
        K_X = params['K_X']
        mu_m1 = params['mu_m1']
        K_S1 = params['K_S1']
        Y_X1 = params['Y_X1']
        mu_m2 = params['mu_m2']
        K_S2 = params['K_S2']
        K_I = params['K_I']
        Y_X2 = params['Y_X2']
        f_IC_S1 = params['f_IC_S1']
        f_IC_S2 = params['f_IC_S2']
        D = params['D']
        
        # Entrées
        S0_in = inputs.get('S0_in', 0.0)  # Charge organique d'entrée
        
        # Vitesses de réaction
        
        # Hydrolyse
        r_H = k_H * (S0 / (K_X + S0)) * X1
        
        # Acidogénèse
        r_1 = mu_m1 * (S1 / (K_S1 + S1)) * X1
        
        # Méthanogénèse avec inhibition
        r_2 = mu_m2 * (S2 / (K_S2 + S2)) * (K_I / (K_I + S2)) * X2
        
        # Équations différentielles
        dS0_dt = D * (S0_in - S0) - r_H
        dS1_dt = -D * S1 + r_H - r_1
        dS2_dt = -D * S2 + r_1 - r_2
        dX1_dt = -D * X1 + Y_X1 * r_1
        dX2_dt = -D * X2 + Y_X2 * r_2
        dIC_dt = -D * IC + f_IC_S1 * r_1 + f_IC_S2 * r_2
        
        return [dS0_dt, dS1_dt, dS2_dt, dX1_dt, dX2_dt, dIC_dt]
    
    def calculate_biogas_production(self, state: List[float], 
                                  params: Dict) -> Dict[str, float]:
        """
        Calcule la production de biogaz à partir de l'état du réacteur
        
        Parameters:
        -----------
        state : List[float]
            État [S0, S1, S2, X1, X2, IC]
        params : Dict
            Paramètres du modèle
            
        Returns:
        --------
        Dict[str, float]
            Productions de gaz
        """
        S0, S1, S2, X1, X2, IC = state
        
        # Éviter valeurs négatives
        S0, S1, S2, X1, X2, IC = map(lambda x: max(x, 1e-6), [S0, S1, S2, X1, X2, IC])
        
        # Paramètres
        mu_m2 = params['mu_m2']
        K_S2 = params['K_S2']
        K_I = params['K_I']
        
        # Taux de méthanogénèse [g COD/L/h]
        r_M = (mu_m2 / 24.0) * (S2 / (K_S2 + S2)) * (K_I / (K_I + S2)) * X2
        
        # Production de CH₄ [Nm³/h]
        CH4_flow = r_M * self.V * self.CH4_conversion
        
        # Production de CO₂ à partir du carbone inorganique [Nm³/h]
        # Approximation : fraction du IC libéré comme CO₂
        CO2_flow = IC * self.V * self.IC_to_CO2 * 0.1  # 10% du IC devient CO₂
        
        # Biogaz total
        biogas_total = CH4_flow + CO2_flow
        
        # Pourcentage CH₄
        CH4_percent = (CH4_flow / biogas_total * 100) if biogas_total > 0 else 0
        
        return {
            'CH4_flow': CH4_flow,           # Nm³/h
            'CO2_flow': CO2_flow,           # Nm³/h
            'biogas_total': biogas_total,   # Nm³/h
            'CH4_percent': CH4_percent,     # %
            'r_M': r_M                      # g COD/L/h
        }
    
    def simulate_step(self, current_state: List[float], 
                     params: Dict, inputs: Dict, dt: float = 1.0) -> Tuple[List[float], Dict]:
        """
        Simule un pas de temps du modèle AM2
        
        Parameters:
        -----------
        current_state : List[float]
            État actuel
        params : Dict
            Paramètres du modèle
        inputs : Dict
            Entrées du système
        dt : float
            Pas de temps en heures
            
        Returns:
        --------
        Tuple[List[float], Dict]
            (nouvel_état, production_biogaz)
        """
        # Intégration numérique
        t_span = [0, dt/24.0]  # Convertir heures en jours
        
        try:
            # Résolution ODE
            solution = odeint(self.am2_equations, current_state, t_span, 
                            args=(params, inputs))
            new_state = solution[-1].tolist()
            
            # Éviter valeurs négatives
            new_state = [max(x, 1e-6) for x in new_state]
            
        except Exception as e:
            print(f"⚠️ Erreur intégration ODE: {e}")
            new_state = current_state.copy()
        
        # Calcul production biogaz
        biogas_production = self.calculate_biogas_production(new_state, params)
        
        return new_state, biogas_production
    
    def simulate_timeseries(self, time_hours: np.ndarray, 
                          params_series: List[Dict], 
                          inputs_series: List[Dict],
                          initial_state: List[float] = None) -> pd.DataFrame:
        """
        Simule une série temporelle complète
        
        Parameters:
        -----------
        time_hours : np.ndarray
            Vecteur temps en heures
        params_series : List[Dict]
            Paramètres pour chaque pas de temps
        inputs_series : List[Dict]
            Entrées pour chaque pas de temps
        initial_state : List[float]
            État initial
            
        Returns:
        --------
        pd.DataFrame
            Résultats de simulation
        """
        if initial_state is None:
            state = list(self.default_initial_state.values())
        else:
            state = initial_state.copy()
        
        results = []
        
        for i, t in enumerate(time_hours):
            # Paramètres et entrées pour ce pas de temps
            params = params_series[min(i, len(params_series)-1)]
            inputs = inputs_series[min(i, len(inputs_series)-1)]
            
            # Simulation
            if i > 0:  # Pas le premier pas
                dt = time_hours[i] - time_hours[i-1]
                state, biogas = self.simulate_step(state, params, inputs, dt)
            else:
                biogas = self.calculate_biogas_production(state, params)
            
            # Stockage résultats
            result = {
                'time': t,
                'S0': state[0], 'S1': state[1], 'S2': state[2],
                'X1': state[3], 'X2': state[4], 'IC': state[5],
                **biogas
            }
            results.append(result)
        
        return pd.DataFrame(results)
    
    def update_params_from_model(self, base_params: Dict, 
                                 corrections: Dict = None, 
                                 method: str = 'multiplicative') -> Dict:
        """
        Met à jour les paramètres AM2 avec des corrections provenant de n'importe quel modèle
        
        Parameters:
        -----------
        base_params : Dict
            Paramètres de base
        corrections : Dict
            Dictionnaire des corrections {param_name: correction_value}
            Peut venir de LSTM, optimisation bayésienne, ou autre
        method : str
            Méthode d'application des corrections:
            - 'multiplicative': param_new = param_base * correction
            - 'additive': param_new = param_base + correction
            - 'direct': param_new = correction (remplacement direct)
            
        Returns:
        --------
        Dict
            Paramètres mis à jour
        """
        if corrections is None:
            return base_params.copy()
        
        updated_params = base_params.copy()
        
        for param_name, correction in corrections.items():
            if param_name in updated_params:
                
                if method == 'multiplicative':
                    # Facteur multiplicatif (pour LSTM avec exp)
                    if isinstance(correction, (list, np.ndarray)):
                        correction_factor = np.exp(correction[0]) if len(correction) > 0 else 1.0
                    else:
                        correction_factor = np.exp(correction) if correction is not None else 1.0
                    updated_params[param_name] = base_params[param_name] * correction_factor
                    
                elif method == 'additive':
                    # Correction additive
                    if isinstance(correction, (list, np.ndarray)):
                        correction_value = correction[0] if len(correction) > 0 else 0.0
                    else:
                        correction_value = correction if correction is not None else 0.0
                    updated_params[param_name] = base_params[param_name] + correction_value
                    
                elif method == 'direct':
                    # Remplacement direct (pour optimisation)
                    if isinstance(correction, (list, np.ndarray)):
                        new_value = correction[0] if len(correction) > 0 else base_params[param_name]
                    else:
                        new_value = correction if correction is not None else base_params[param_name]
                    updated_params[param_name] = new_value
                
                # Assurer que les paramètres restent dans des limites raisonnables
                updated_params[param_name] = max(updated_params[param_name], 1e-6)
        
        return updated_params
    
    def update_params_from_lstm(self, base_params: Dict, 
                               lstm_output: np.ndarray) -> Dict:
        """
        DÉPRÉCIÉ: Utiliser update_params_from_model() à la place
        Met à jour les paramètres AM2 avec les sorties LSTM (rétrocompatibilité)
        """
        print("⚠️ update_params_from_lstm est déprécié, utilisez update_params_from_model")
        
        # Noms des paramètres LSTM traditionnels
        param_names = ['k_H', 'mu_m1', 'mu_m2', 'Y_X1', 'Y_X2', 'K_S2', 'K_I']
        
        corrections = {}
        for i, param_name in enumerate(param_names):
            if i < len(lstm_output):
                corrections[param_name] = lstm_output[i]
        
        return self.update_params_from_model(base_params, corrections, method='multiplicative')
