classdef mlp
    
    properties
        
        number_of_inputs_per_cell = 3;
        number_of_hidden_units = 20;
        
        input_to_hidden_weights;
        hidden_to_output_weights;
        
        weight_matrices_dimensions;
        
    end
    
    methods
        
        function mlp_object = mlp()
            
            mlp_input_to_hidden_weight_rows = mlp_object.number_of_inputs_per_cell;
            mlp_input_to_hidden_weight_columns = mlp_object.number_of_hidden_units;
            mlp_object.input_to_hidden_weights = (rand(mlp_input_to_hidden_weight_rows, mlp_input_to_hidden_weight_columns)-0.5)/10;
            
            mlp_hidden_to_output_weight_rows = mlp_object.number_of_hidden_units + 1;
            number_of_outputs = 1;
            mlp_hidden_to_output_weight_columns = number_of_outputs;
            mlp_object.hidden_to_output_weights = (rand(mlp_hidden_to_output_weight_rows, mlp_hidden_to_output_weight_columns)-0.5)/10;
            
            number_of_weight_matrices = 2;
            mlp_object.weight_matrices_dimensions = [...
                max([mlp_input_to_hidden_weight_rows,mlp_hidden_to_output_weight_rows]),...
                max([mlp_input_to_hidden_weight_columns,mlp_hidden_to_output_weight_columns]),...
                number_of_weight_matrices];
            
        end
        
        function [mlp_object, output_power_level, varargout] = ...
                run_point( mlp_object, x_input, y_input, varargin) %targets in -> jacobian out
            
            if length(varargin) == 1
                power_level_target = varargin{1};
                backpropagate = true;
            else
                backpropagate = false;
            end
            
            if backpropagate
                
                input_signal = struct(...
                    'io_value', num2cell([x_input, y_input, 1]),...
                    'past_weight_partials',deal(zeros(mlp_object.weight_matrices_dimensions)));
                        
            else
                
                input_signal = struct(...
                    'io_value', num2cell([x_input, y_input, 1]));
                
            end
                    
            hidden_signal = io_node(...
                            input_signal,...
                            mlp_object.input_to_hidden_weights,...
                            1,...
                            'tanh');
                        
            hidden_signal(end+1).io_value = 1; %ok<SAGROW>
            if backpropagate
                hidden_signal(end).past_weight_partials = zeros(mlp_object.weight_matrices_dimensions);
            end
                        
            output_signal = io_node(...
                            hidden_signal,...
                            mlp_object.hidden_to_output_weights,...
                            2,...
                            'tanh');
            
            if backpropagate
                
                jacobian_with_zeros = ...
                    (output_signal.io_value-power_level_target)*...
                            reshape(output_signal.past_weight_partials,[],1);
                
                jacobian_with_zeros=reshape(jacobian_with_zeros,mlp_object.weight_matrices_dimensions);
                
                jacobian = [reshape(jacobian_with_zeros(1:mlp_object.number_of_inputs_per_cell,1:mlp_object.number_of_hidden_units,1),[],1);reshape(jacobian_with_zeros(1:mlp_object.number_of_hidden_units+1,1,2),[],1)];
                
                varargout = cell(1);
                varargout{1} = jacobian;
                
            else
                
                varargout = {};
                
            end
            
            output_power_level = output_signal.io_value;
         
        end
        
    end
    
end