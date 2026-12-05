classdef (Abstract) ukf_trainable_network
    
    properties (GetAccess = public, SetAccess = protected)
        
        %weights associated with different network components
        %each weight matrix (or vector or tensor) is stored in a cell
        weights
        
        validation_inputs
        validation_targets
        
        average_error_over_validation_samples
    end

    methods
        
        %get weights in multiple outputs
        function varargout = getweights(ukf_trainable_network_object)
            varargout = ukf_trainable_network_object.weights;
        end
        
        %set weights in multiple inputs
        function network_with_updated_weights = set_weights(ukf_trainable_network_object, varargin)
            ukf_trainable_network_object.weights = varargin;
            network_with_updated_weights = ukf_trainable_network_object;
        end
        
        
        %optional for visualization during training
        %should use existing figure as for ukf_train_and_validate function
        function [ukf_trainable_network_object, average_error_over_validation_samples] = validate(ukf_trainable_network_object, weights)
            
            ukf_trainable_network_object.weights = weights;
            
            validation_inputs_size = size(ukf_trainable_network_object.validation_inputs);
            validation_targets_size = size(ukf_trainable_network_object.validation_targets);

            input_size = validation_inputs_size(2:end);
            output_size = validation_targets_size(2:end);
            
            %fun lines of code
            input_indexing_cell_array = cellfun(@(dimension_size) 1:dimension_size, num2cell(input_size), 'UniformOutput',false);
            output_indexing_cell_array = cellfun(@(dimension_size) 1:dimension_size, num2cell(output_size), 'UniformOutput',false);
            
            validation_predictions = zeros(size(ukf_trainable_network_object.validation_targets));
            for validation_sample_index = 1:size(ukf_trainable_network_object.validation_inputs,1)
            
                %anther fun line of code
                validation_predictions(validation_sample_index, output_indexing_cell_array{:}) = ...
                    ukf_trainable_network_object.get_prediction(ukf_trainable_network_object.validation_inputs(validation_sample_index,input_indexing_cell_array{:}));
                
            end
            
            ukf_trainable_network_object.average_error_over_validation_samples(end+1) = mean(abs(validation_predictions(:)-ukf_trainable_network_object.validation_targets(:)));
            if ismethod(ukf_trainable_network_object, 'validation_display')
                ukf_trainable_network_object = ukf_trainable_network_object.validation_display(ukf_trainable_network_object.average_error_over_validation_samples, ukf_trainable_network_object.validation_inputs, ukf_trainable_network_object.validation_targets, validation_predictions);
            else
                plot(ukf_trainable_network_object.average_error_over_validation_samples);
            end
            average_error_over_validation_samples = ukf_trainable_network_object.average_error_over_validation_samples;
        end
        
    end      
        
    methods (Abstract)
        
        %constructor should initialize weights (most likely randomly)
        
        %use stored weights
        prediction = get_prediction(ukf_trainable_network_object, input)
        
        %try temporary weights (the varargin)
        prediction = get_prediction_with_temporary_weights(ukf_trainable_network_object, input, varargin)
        
    end
    
    methods (Abstract)
        
        ukf_trainable_network= validation_display(ukf_trainable_network, average_error_over_validation_samples,validation_inputs, validation_targets, validation_predictions)
        
    end
    
end