classdef mlp_demo_class < ukf_trainable_network

    
    methods
        
        function mlp_demo_class_object = mlp_demo_class(number_of_hidden_units, validation_inputs, validation_targets)
            
            input_to_hidden_weights = (rand(3, number_of_hidden_units)-.5)/10;
            hidden_to_output_weights = (rand(number_of_hidden_units + 1, 1)-.5)/10;
            
            mlp_demo_class_object.weights = {input_to_hidden_weights, hidden_to_output_weights};
            
            mlp_demo_class_object.validation_inputs = validation_inputs;
            mlp_demo_class_object.validation_targets = validation_targets;
            
            mlp_demo_class_object.average_error_over_validation_samples = [];
        end
       
        function prediction = get_prediction(ukf_trainable_network_object, input)
            
            hidden_state = 1./(1+exp(-1*([input, 1] * ukf_trainable_network_object.weights{1})));
    
            last_layer_in = [hidden_state, 1] * ukf_trainable_network_object.weights{2};
    
            prediction = 1/(1+exp(-1*last_layer_in)); %#ok<*AGROW>

        end
        
        function prediction = get_prediction_with_temporary_weights(ukf_trainable_network_object, input, varargin)
            
            ukf_trainable_network_object = ukf_trainable_network_object.set_weights(varargin{:});
            
            prediction = ukf_trainable_network_object.get_prediction(input);
        
        end
    
    end
    
    methods (Static)
        
        %ignore targets for this display
        function validation_display(average_error_over_validation_samples, validation_inputs,valiation_targets, validation_predictions) %#ok<INUSL>
            
            visualization_matrix = [];
            
            for visualization_sample_index = 1:length(validation_predictions)
                visualization_matrix(validation_inputs(visualization_sample_index, 1), ...
                                     validation_inputs(visualization_sample_index, 2))= ...
                    validation_predictions(visualization_sample_index);
            end
            
            subplot(1,2,1);
            plot(average_error_over_validation_samples);
            
            subplot(1,2,2);
            imshow(visualization_matrix,[]);
            pause(0.1);
        end
    end
    
end